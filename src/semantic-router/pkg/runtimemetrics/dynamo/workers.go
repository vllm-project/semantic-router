package dynamo

import (
	"bytes"
	"errors"
	"math"
	"strconv"
	"strings"

	dto "github.com/prometheus/client_model/go"
	"github.com/prometheus/common/expfmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

const (
	prefix      = "dynamo_frontend_"
	ready       = "model_ready"
	active      = "active_requests"
	awaiting    = "awaiting_first_token_requests"
	inputTotal  = "input_tokens_total"
	totalBlocks = "model_total_kv_blocks"
	blockSize   = "model_kv_cache_block_size"
	inventory   = "router_workers"
	membership  = "router_worker_state"
	requests    = "worker_active_requests"
	blocks      = "worker_active_decode_blocks"
	pending     = "router_queue_pending_requests"
	started     = "metrics_start_time_seconds"
	hitSum      = "cached_tokens_sum"
	hitCount    = "cached_tokens_count"
	promptSum   = "input_sequence_tokens_sum"
	promptCount = "input_sequence_tokens_count"
)

var errInvalidMetrics = errors.New("invalid Dynamo frontend metrics")

type rankMetrics map[string]map[uint64]*rank

type scrape struct {
	pools    map[string]*pool
	workers  rankMetrics
	owners   map[string]string
	start    float64
	hasReady bool
}

// Inventory is scoped to a model and target group. A rollout can expose
// several groups for the same served model in a single frontend scrape.
type targetGroup struct {
	namespace, component, endpoint, workerType string
}

type groupInventory struct {
	available, members int
	hasAvailable       bool
}

type queueKey struct {
	workerType, policyClass string
}

type pool struct {
	values     map[string]int
	groups     map[targetGroup]*groupInventory
	otherRoles bool
	available  int
	ids        []string
	queued     map[queueKey]int
}

type rank struct {
	prefill, decode, blocks *int
}

// Keep the projection small even when the endpoint exports large unrelated
// histograms. Parse sample lines as untyped values, including histogram sums
// and counts. Let expfmt handle label escaping, ordering and numeric syntax.
func decodeWorkers(body []byte) (*scrape, error) {
	var samples bytes.Buffer
	for line := range bytes.Lines(body) {
		line = bytes.TrimSpace(line)
		if !bytes.HasPrefix(line, []byte(prefix)) {
			continue
		}
		i := bytes.IndexAny(line, "{ \t")
		if i < 0 {
			return nil, errInvalidMetrics
		}
		switch string(line[len(prefix):i]) {
		case ready, active, awaiting, inputTotal, totalBlocks, blockSize, inventory, membership,
			requests, blocks, pending, started, hitSum, hitCount, promptSum, promptCount:
			samples.Write(line)
			samples.WriteByte('\n')
		}
	}
	var parser expfmt.TextParser
	families, err := parser.TextToMetricFamilies(&samples)
	if err != nil {
		return nil, errInvalidMetrics
	}
	d := &scrape{pools: make(map[string]*pool), workers: make(rankMetrics), owners: make(map[string]string)}
	for name, family := range families {
		for _, metric := range family.Metric {
			if err := d.add(strings.TrimPrefix(name, prefix), metric); err != nil {
				return nil, err
			}
		}
	}
	if !d.hasReady && (d.start == 0 || len(d.owners) != 0) {
		return nil, errInvalidMetrics
	}
	return d, nil
}

// Dynamo's built-in selector labels ordinary aggregated workers as "decode".
func isPoolWorker(workerType string) bool {
	return workerType == "aggregated" || workerType == "decode"
}

func (d *scrape) add(key string, m *dto.Metric) error {
	v := m.GetUntyped().GetValue()
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
		return errInvalidMetrics
	}
	if key == started {
		if d.start != 0 || v == 0 {
			return errInvalidMetrics
		}
		d.start = v
		return nil
	}
	if v >= float64(math.MaxInt) || v != math.Trunc(v) {
		return errInvalidMetrics
	}
	n := int(v)
	labels := make(map[string]string, len(m.Label))
	for _, pair := range m.Label {
		labels[pair.GetName()] = pair.GetValue()
	}
	if key == requests || key == blocks {
		return d.addRank(key, labels, n)
	}
	name := labels["model"]
	if name == "" || name != strings.TrimSpace(name) {
		return errInvalidMetrics
	}
	p := d.pools[name]
	if p == nil {
		p = &pool{values: make(map[string]int), groups: make(map[targetGroup]*groupInventory), queued: make(map[queueKey]int)}
		d.pools[name] = p
	}
	switch key {
	case inventory, membership:
		return d.addInventory(p, key, labels, n)
	case pending:
		if !isPoolWorker(labels["worker_type"]) {
			return nil
		}
		class := queueKey{labels["worker_type"], labels["policy_class"]}
		if _, ok := p.queued[class]; ok {
			return errInvalidMetrics
		}
		p.queued[class] = n
	default:
		if key == ready {
			if n > 1 {
				return errInvalidMetrics
			}
			d.hasReady = true
		}
		if _, ok := p.values[key]; ok {
			return errInvalidMetrics
		}
		p.values[key] = n
	}
	return nil
}

func (d *scrape) addRank(key string, labels map[string]string, n int) error {
	if !isPoolWorker(labels["worker_type"]) {
		return nil
	}
	id := labels["worker_id"]
	dp, err := strconv.ParseUint(labels["dp_rank"], 10, 64)
	if id == "" || err != nil {
		return errInvalidMetrics
	}
	if d.workers[id] == nil {
		d.workers[id] = make(map[uint64]*rank)
	}
	r := d.workers[id][dp]
	if r == nil {
		r = &rank{}
		d.workers[id][dp] = r
	}
	switch {
	case key == blocks && r.blocks == nil:
		r.blocks = &n
	case key == requests && labels["request_phase"] == "prefill" && r.prefill == nil:
		r.prefill = &n
	case key == requests && labels["request_phase"] == "decode" && r.decode == nil:
		r.decode = &n
	default:
		return errInvalidMetrics
	}
	return nil
}

func (d *scrape) addInventory(p *pool, key string, labels map[string]string, n int) error {
	if labels["state"] == "" || labels["worker_type"] == "" {
		return errInvalidMetrics
	}
	if !isPoolWorker(labels["worker_type"]) {
		p.otherRoles = true
		return nil
	}
	state := labels["state"]
	// An explicit pending/excluded count is inventory even if the frontend
	// omits the zero available count. A worker ID alone is not a count.
	unavailable := key == inventory && n > 0 && (state == "pending" || state == "excluded")
	if state != "available" && !unavailable {
		return nil
	}
	target := targetGroup{labels["target_namespace"], labels["target_component"], labels["target_endpoint"], labels["worker_type"]}
	group := p.groups[target]
	if group == nil {
		group = &groupInventory{}
		p.groups[target] = group
	}
	if unavailable {
		return nil
	}
	if key == inventory {
		if group.hasAvailable || n > math.MaxInt-p.available {
			return errInvalidMetrics
		}
		group.available = n
		group.hasAvailable = true
		p.available += n
		return nil
	}
	id := labels["router_worker_id"]
	if id == "" || n != 1 || d.owners[id] != "" {
		return errInvalidMetrics
	}
	group.members++
	d.owners[id] = labels["model"]
	p.ids = append(p.ids, id)
	return nil
}

// A frontend counts demand through stream completion. KV routing also
// reports bookings on each live rank. They overlap and must never be added.
func (p *pool) model(ranks observations) (runtimemetrics.Model, error) {
	m := runtimemetrics.Model{HealthyReplicas: p.available}
	inflight, ok := p.values[active]
	if !ok {
		// Before the first request only the pre-initialized counters exist.
		// A missing series after traffic isn't evidence of an idle model.
		tokens, hasTokens := p.values[inputTotal]
		waiting, hasWaiting := p.values[awaiting]
		if !hasTokens || !hasWaiting || tokens != 0 || waiting != 0 {
			return m, errors.New("dynamo missing active requests")
		}
	}
	m.Inflight = inflight
	// Other policies and newly added workers can lack booking gauges.
	// Fall back to the full frontend count, never a partial worker sum.
	load := inflight
	if ranks.complete {
		load = ranks.booked
	}
	m.Load = float64(load) / float64(p.available)
	pressure, err := p.pressureOf(ranks)
	m.Pressure = pressure
	return m, err
}
