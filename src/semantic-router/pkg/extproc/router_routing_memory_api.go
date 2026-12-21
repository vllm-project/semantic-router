package extproc

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/url"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

const (
	routingMemoryAPIBasePath = "/api/v1/observability/routing-memory"
	routingMemorySessionsAPI = routingMemoryAPIBasePath + "/sessions"
	routingMemoryFleetAPI    = routingMemoryAPIBasePath + "/fleet"
	routingMemoryMockAPI     = routingMemoryAPIBasePath + "/mock"
	// routingMemoryPageLimit caps a page of sessions, and routingMemoryTurnLimit
	// the turns of one session view.
	routingMemoryPageLimit = 200
	routingMemoryTurnLimit = 500
	// routingMemoryCacheTTL is the prompt cache a warm curve assumes.
	routingMemoryCacheTTL = 300
)

// handleRoutingMemoryAPI serves the routing-memory API from Router Replay:
// each session's turns as the session policy saw them, labels and numbers
// only.
func (r *OpenAIRouter) handleRoutingMemoryAPI(ctx context.Context, method, path, rawQuery string) *ext_proc.ProcessingResponse {
	if method != "GET" {
		return r.createErrorResponse(405, "method not allowed")
	}
	if path == routingMemoryMockAPI {
		return r.createJSONResponse(200, routerreplay.RoutingMemoryMockSample())
	}
	if !r.hasRouterReplayRecorders() {
		return r.createErrorResponse(404, "routing memory needs Router Replay")
	}
	values, err := url.ParseQuery(rawQuery)
	if err != nil {
		return r.createErrorResponse(400, "invalid query parameters")
	}
	window, err := parseRoutingMemoryWindow(values.Get("since"))
	if err != nil {
		return r.createErrorResponse(400, err.Error())
	}
	window.filters = store.QueryFilters{Recipe: values.Get("recipe"), Harness: values.Get("harness"), HasSession: true, Since: window.filters.Since}
	switch {
	case path == routingMemorySessionsAPI:
		return r.routingMemorySessionList(ctx, window, values)
	case strings.HasPrefix(path, routingMemorySessionsAPI+"/"):
		return r.routingMemorySessionView(ctx, window, strings.TrimPrefix(path, routingMemorySessionsAPI+"/"))
	case path == routingMemoryFleetAPI:
		return r.routingMemoryFleet(ctx, window, values.Get("group_by"))
	}
	return r.createErrorResponse(404, "unknown routing-memory endpoint")
}

// routingMemoryDefaultWindow is what the session list and the fleet read
// without since: the last day, filtered in the store on the record time.
const routingMemoryDefaultWindow = 24 * time.Hour

// routingMemoryWindow is the records a routing-memory read selects: its
// filters, and a window back from the time of each scan (relative), or the
// filters' own Since (an instant the caller named).
type routingMemoryWindow struct {
	filters  store.QueryFilters
	relative time.Duration
}

// parseRoutingMemoryWindow reads since: empty is the default window; 24h, 90m
// or 7d a window back from each scan; an RFC 3339 time an instant.
func parseRoutingMemoryWindow(since string) (routingMemoryWindow, error) {
	if since == "" {
		return routingMemoryWindow{relative: routingMemoryDefaultWindow}, nil
	}
	if at, err := time.Parse(time.RFC3339, since); err == nil {
		return routingMemoryWindow{filters: store.QueryFilters{Since: at}}, nil
	}
	var window time.Duration
	if days, ok := strings.CutSuffix(since, "d"); ok {
		if n, err := strconv.Atoi(days); err == nil && n > 0 && n <= 3650 {
			window = time.Duration(n) * 24 * time.Hour
		}
	} else if d, err := time.ParseDuration(since); err == nil && d > 0 {
		window = d
	}
	if window == 0 {
		return routingMemoryWindow{}, errors.New("since must be a window (24h, 7d) or an RFC 3339 time")
	}
	return routingMemoryWindow{relative: window}, nil
}

// at is the window's filters for a read made at now.
func (w routingMemoryWindow) at(now time.Time) store.QueryFilters {
	filters := w.filters
	if w.relative > 0 {
		filters.Since = now.Add(-w.relative)
	}
	return filters
}

// A routing-memory read answers from the last finished scan of its window,
// whose session views are built once when it finishes. A
// scan older than routingMemoryScanTTL is replaced in the background, on the
// Replay store's own read budget, so no read waits on it; only the first read
// of a window waits, at most routingMemoryColdWait, and then answers 503.
// routingMemoryIdle drops the scans of windows nobody read for that long.
var (
	routingMemoryScanTTL  = 30 * time.Second
	routingMemoryColdWait = 2 * time.Second
	routingMemoryIdle     = 30 * time.Minute
)

var errRoutingMemoryWarming = errors.New("routing memory is still reading Router Replay; retry shortly")

type routingMemoryScanKey struct {
	router   *OpenAIRouter
	filters  store.QueryFilters
	relative time.Duration
}

// routingMemoryScan is one window's last finished scan, each session's view
// built once from it, and the refresh in progress, if any (closed when it
// ends). routingMemoryScans' lock guards it.
type routingMemoryScan struct {
	views      map[string]routerreplay.RoutingMemorySessionView
	info       routerreplay.RoutingMemoryScanInfo
	finished   time.Time
	err        error
	refreshing chan struct{}
	readAt     time.Time
}

var routingMemoryScans = struct {
	sync.Mutex
	entries map[routingMemoryScanKey]*routingMemoryScan
}{entries: map[routingMemoryScanKey]*routingMemoryScan{}}

// routingMemoryViews is the view of each session the window selects, from the
// window's last finished scan. Callers must not change the views.
func (r *OpenAIRouter) routingMemoryViews(ctx context.Context, window routingMemoryWindow) (map[string]routerreplay.RoutingMemorySessionView, routerreplay.RoutingMemoryScanInfo, error) {
	key := routingMemoryScanKey{router: r, filters: window.filters, relative: window.relative}
	routingMemoryScans.Lock()
	now := time.Now()
	for cached, scan := range routingMemoryScans.entries {
		if now.Sub(scan.readAt) >= routingMemoryIdle && scan.refreshing == nil {
			delete(routingMemoryScans.entries, cached)
		}
	}
	scan := routingMemoryScans.entries[key]
	if scan == nil {
		scan = &routingMemoryScan{}
		routingMemoryScans.entries[key] = scan
	}
	scan.readAt = now
	if scan.refreshing == nil && (scan.views == nil || now.Sub(scan.finished) >= routingMemoryScanTTL) {
		scan.refreshing = make(chan struct{})
		go r.refreshRoutingMemory(context.WithoutCancel(ctx), window, scan)
	}
	if scan.views != nil {
		views, info := scan.views, scan.info
		routingMemoryScans.Unlock()
		return views, info, nil
	}
	refreshing := scan.refreshing
	routingMemoryScans.Unlock()
	select {
	case <-refreshing:
	case <-time.After(routingMemoryColdWait):
		return nil, routerreplay.RoutingMemoryScanInfo{}, errRoutingMemoryWarming
	case <-ctx.Done():
		return nil, routerreplay.RoutingMemoryScanInfo{}, ctx.Err()
	}
	routingMemoryScans.Lock()
	defer routingMemoryScans.Unlock()
	if scan.views == nil {
		return nil, routerreplay.RoutingMemoryScanInfo{}, scan.err
	}
	return scan.views, scan.info, nil
}

// refreshRoutingMemory scans the window again, on a context the request that
// started it doesn't cancel; a failed scan keeps the last finished one.
func (r *OpenAIRouter) refreshRoutingMemory(ctx context.Context, window routingMemoryWindow, scan *routingMemoryScan) {
	filters := window.at(time.Now())
	sessions, err := r.scanRoutingMemorySessions(ctx, filters)
	var views map[string]routerreplay.RoutingMemorySessionView
	if err == nil {
		views = make(map[string]routerreplay.RoutingMemorySessionView, len(sessions))
		for id, records := range sessions {
			views[id] = r.buildRoutingMemoryView(id, records)
		}
	} else {
		logging.ComponentWarnEvent("extproc", "routing_memory_scan_failed", map[string]interface{}{"error": err.Error()})
	}
	finished := time.Now()
	routingMemoryScans.Lock()
	defer routingMemoryScans.Unlock()
	scan.err = err
	if err == nil {
		scan.views, scan.finished = views, finished
		scan.info = routerreplay.RoutingMemoryScanInfo{RefreshedAt: finished.UTC().Format(time.RFC3339)}
		if !filters.Since.IsZero() {
			scan.info.Since = filters.Since.UTC().Format(time.RFC3339)
		}
	}
	close(scan.refreshing)
	scan.refreshing = nil
}

// routingMemoryReadError answers a read that has no scan to serve.
func (r *OpenAIRouter) routingMemoryReadError(err error) *ext_proc.ProcessingResponse {
	if errors.Is(err, errRoutingMemoryWarming) {
		return r.createErrorResponse(503, err.Error())
	}
	return r.createErrorResponse(500, "router replay storage query failed")
}

func (r *OpenAIRouter) scanRoutingMemorySessions(ctx context.Context, filters store.QueryFilters) (map[string][]routerreplay.RoutingRecord, error) {
	sessions := map[string][]routerreplay.RoutingRecord{}
	for _, reader := range r.routerReplayReaders() {
		if err := reader.ScanRoutingMemory(ctx, filters, func(record routerreplay.RoutingRecord) error {
			if record.SessionID != "" {
				sessions[record.SessionID] = append(sessions[record.SessionID], record)
			}
			return nil
		}); err != nil {
			return nil, err
		}
	}
	for id := range sessions {
		records := sessions[id]
		sort.SliceStable(records, func(i, j int) bool {
			if records[i].Timestamp.Equal(records[j].Timestamp) {
				return records[i].ID < records[j].ID
			}
			return records[i].Timestamp.Before(records[j].Timestamp)
		})
	}
	return sessions, nil
}

// routingMemorySessionID finds the session a ref names among the sessions the
// filters select, from the stores' session lists. ok is false when a store
// can't list its sessions; the caller then scans.
func (r *OpenAIRouter) routingMemorySessionID(ctx context.Context, filters store.QueryFilters, ref string) (id string, found, ok bool, err error) {
	for _, reader := range r.routerReplayReaders() {
		ids, listed, listErr := reader.SessionIDs(ctx, filters)
		if listErr != nil {
			return "", false, true, listErr
		}
		if !listed {
			return "", false, false, nil
		}
		for _, candidate := range ids {
			if routingMemorySessionRef(candidate) == ref {
				return candidate, true, true, nil
			}
		}
	}
	return "", false, true, nil
}

func (r *OpenAIRouter) routingMemorySessionList(ctx context.Context, window routingMemoryWindow, values url.Values) *ext_proc.ProcessingResponse {
	views, info, err := r.routingMemoryViews(ctx, window)
	if err != nil {
		return r.routingMemoryReadError(err)
	}
	minTurns, _ := strconv.Atoi(values.Get("min_turns"))
	var summaries []routerreplay.RoutingMemorySessionSummary
	for _, view := range views {
		if view.Summary.Turns >= minTurns {
			summaries = append(summaries, view.Summary)
		}
	}
	sortRoutingMemorySummaries(summaries, values.Get("sort"))
	offset, _ := strconv.Atoi(values.Get("cursor"))
	limit, _ := strconv.Atoi(values.Get("limit"))
	if limit <= 0 || limit > routingMemoryPageLimit {
		limit = routingMemoryPageLimit
	}
	list := routerreplay.RoutingMemorySessionList{Sessions: []routerreplay.RoutingMemorySessionSummary{}, RoutingMemoryScanInfo: info}
	if offset >= 0 && offset < len(summaries) {
		end := min(offset+limit, len(summaries))
		list.Sessions = summaries[offset:end]
		if end < len(summaries) {
			next := strconv.Itoa(end)
			list.NextCursor = &next
		}
	}
	return r.createJSONResponse(200, list)
}

func sortRoutingMemorySummaries(summaries []routerreplay.RoutingMemorySessionSummary, by string) {
	sort.Slice(summaries, func(i, j int) bool {
		a, b := summaries[i], summaries[j]
		switch by {
		case "turns":
			if a.Turns != b.Turns {
				return a.Turns > b.Turns
			}
		case "cost":
			if a.CostUSD.Actual != b.CostUSD.Actual {
				return a.CostUSD.Actual > b.CostUSD.Actual
			}
		}
		if a.LastAt != b.LastAt {
			return a.LastAt > b.LastAt
		}
		return a.SessionRef < b.SessionRef
	})
}

func (r *OpenAIRouter) routingMemorySessionView(ctx context.Context, window routingMemoryWindow, ref string) *ext_proc.ProcessingResponse {
	// One session's view reads that session alone when the stores can list
	// their sessions: a session active in the window, with all of its turns.
	if id, found, ok, err := r.routingMemorySessionID(ctx, window.at(time.Now()), ref); ok {
		if err != nil {
			return r.createErrorResponse(500, "router replay storage query failed")
		}
		if !found {
			return r.createErrorResponse(404, "session not found")
		}
		filters := window.filters
		filters.SessionID, filters.Since = id, time.Time{}
		sessions, scanErr := r.scanRoutingMemorySessions(ctx, filters)
		if scanErr != nil {
			return r.createErrorResponse(500, "router replay storage query failed")
		}
		return r.createJSONResponse(200, r.buildRoutingMemoryView(id, sessions[id]))
	}
	views, _, err := r.routingMemoryViews(ctx, window)
	if err != nil {
		return r.routingMemoryReadError(err)
	}
	for id, view := range views {
		if routingMemorySessionRef(id) == ref {
			return r.createJSONResponse(200, view)
		}
	}
	return r.createErrorResponse(404, "session not found")
}

// routingMemorySessionRef names a session in the API without its id: an
// HMAC of the id under the deployment's secret, 16 hex characters.
func routingMemorySessionRef(sessionID string) string {
	secret, _ := stickyToolIdentitySecret()
	mac := hmac.New(sha256.New, []byte("routing-memory-ref\n"+secret))
	_, _ = mac.Write([]byte(sessionID))
	return hex.EncodeToString(mac.Sum(nil))[:16]
}

// routingMemoryTurnRecords groups a session's records by user turn.
func routingMemoryTurnRecords(records []routerreplay.RoutingRecord) [][]routerreplay.RoutingRecord {
	if !slices.ContainsFunc(records, routingMemoryMainTurn) {
		var turns [][]routerreplay.RoutingRecord
		for index, record := range records {
			if index == 0 || record.TurnIndex != records[index-1].TurnIndex {
				turns = append(turns, nil)
			}
			turns[len(turns)-1] = append(turns[len(turns)-1], record)
		}
		return turns
	}
	// The main agent's turns are the session's: a subagent's calls, side
	// requests and Looper hops belong to the turn they ran in, and those
	// before the first follow its first call.
	var turns [][]routerreplay.RoutingRecord
	var before []routerreplay.RoutingRecord
	turnIndex := 0
	for _, record := range records {
		switch {
		case routingMemoryMainTurn(record) && (len(turns) == 0 || record.TurnIndex != turnIndex):
			turns, turnIndex = append(turns, []routerreplay.RoutingRecord{record}), record.TurnIndex
		case len(turns) == 0:
			before = append(before, record)
		default:
			turns[len(turns)-1] = append(turns[len(turns)-1], record)
		}
	}
	turns[0] = slices.Insert(turns[0], 1, before...)
	return turns
}

// routingMemoryMainTurn reports a call a user turn of the session's main
// agent sent: not a subagent's, a Looper hop, or a side request such as a
// title, a compaction or another auxiliary call.
func routingMemoryMainTurn(record routerreplay.RoutingRecord) bool {
	if agentOf(record) != "" || record.ParentRequestID != "" || !record.RequestKind.IsTurn() {
		return false
	}
	if agent := record.Agent; agent != nil {
		switch agent.RequestClass {
		case config.AgentRequestClassSubagent, config.AgentRequestClassCompaction, config.AgentRequestClassAuxiliary:
			return false
		}
	}
	return true
}

// routingMemoryTrace is the session policy's decision a turn's first record
// carries.
func routingMemoryTrace(record routerreplay.RoutingRecord) (sessionpolicy.Trace, bool) {
	raw, ok := record.SessionPolicy["utility"]
	if !ok {
		return sessionpolicy.Trace{}, false
	}
	if encoded, isRaw := raw.(json.RawMessage); isRaw {
		var trace sessionpolicy.Trace
		return trace, json.Unmarshal(encoded, &trace) == nil
	}
	encoded, err := json.Marshal(raw)
	if err != nil {
		return sessionpolicy.Trace{}, false
	}
	var trace sessionpolicy.Trace
	return trace, json.Unmarshal(encoded, &trace) == nil
}

// buildRoutingMemoryView is a session's view from its records.
func (r *OpenAIRouter) buildRoutingMemoryView(sessionID string, records []routerreplay.RoutingRecord) routerreplay.RoutingMemorySessionView {
	groups := routingMemoryTurnRecords(records)
	if len(groups) > routingMemoryTurnLimit {
		groups = groups[len(groups)-routingMemoryTurnLimit:]
	}
	view := routerreplay.RoutingMemorySessionView{
		Segments: []routerreplay.RoutingMemorySegment{}, Turns: []routerreplay.RoutingMemoryTurn{},
		Transitions: []routerreplay.RoutingMemoryTransition{},
	}
	summary := routerreplay.RoutingMemorySessionSummary{
		SessionRef: routingMemorySessionRef(sessionID), Recipe: records[0].Recipe, ClientProtocol: routingMemoryClientProtocol(records),
	}
	if agent := records[0].Agent; agent != nil {
		summary.Harness = agent.Harness
	}
	traces := make([]*sessionpolicy.Trace, len(groups))
	for index, group := range groups {
		if trace, ok := routingMemoryTrace(group[0]); ok {
			traces[index] = &trace
		}
	}
	var keepStep routerreplay.RoutingMemoryStep
	segments := map[int]*routerreplay.RoutingMemorySegment{}
	var lastAt time.Time
	for index, group := range groups {
		turn := r.routingMemoryTurn(index, group, traces, lastAt)
		if index == 0 {
			keepStep = turn.Step
		}
		turn.Counterfactual.AlwaysKeep = routerreplay.RoutingMemoryPricedStep{Step: keepStep, Cost: r.routingMemoryCost(keepStep.Model, group).Total}
		turn.Counterfactual.AlwaysBest = routerreplay.RoutingMemoryPricedStep{Step: turn.Step, Cost: turn.Cost.Total}
		summary.CostUSD.Actual += turn.Cost.Total
		summary.CostUSD.AlwaysKeep += turn.Counterfactual.AlwaysKeep.Cost
		summary.Requests += turn.Requests
		for _, record := range group {
			if record.FromCache {
				// The hit made no provider call: it neither read nor saved a
				// provider cache.
				continue
			}
			read := replayTokens(record.CachedPromptTokens)
			summary.Cache.ReadTokens += read
			summary.Cache.WriteTokens += replayTokens(record.CacheWriteTokens)
			pricing := r.sessionTurnPricing(record.SelectedModel)
			summary.Cache.SavingsUSD += float64(read) * (pricing.PromptPer1M - pricing.CachedInputPer1M) / 1e6
		}
		if index > 0 {
			previous := view.Turns[index-1].Step
			if previous != turn.Step {
				summary.Switches++
				view.Transitions = addRoutingMemoryTransition(view.Transitions, previous, turn.Step)
				if index > 1 && index <= len(view.Turns) && slices.ContainsFunc(view.Turns[max(0, index-4):index-1], func(t routerreplay.RoutingMemoryTurn) bool { return t.Step == turn.Step }) {
					summary.Flaps++
				}
			} else {
				view.Transitions = addRoutingMemoryTransition(view.Transitions, previous, turn.Step)
			}
		}
		if turn.Chosen == sessionpolicy.ActionModelUp || turn.Chosen == sessionpolicy.ActionEffortUp {
			summary.Escalations++
		}
		if turn.Source != sessionpolicy.SourceUnrecorded {
			summary.Recorded++
		}
		if turn.Source == sessionpolicy.SourceFallback {
			summary.Fallbacks++
			if turn.FallbackCause == sessionpolicy.FallbackUnavailable {
				summary.Unavailable++
			}
		}
		addRoutingMemorySegment(segments, turn, traces[index], index, view.Turns)
		view.Turns = append(view.Turns, turn)
		for _, record := range group {
			lastAt = laterTime(lastAt, record.Timestamp)
		}
	}
	for index := range view.Turns {
		view.Turns[index].Outcome = routingMemoryOutcome(view.Turns, index)
	}
	ids := make([]int, 0, len(segments))
	for id := range segments {
		ids = append(ids, id)
	}
	sort.Ints(ids)
	for _, id := range ids {
		segment := segments[id]
		if len(view.Turns) > 0 && view.Turns[len(view.Turns)-1].SegmentID != id {
			segment.Status = "left"
		}
		view.Segments = append(view.Segments, *segment)
	}
	summary.Turns, summary.Segments = len(view.Turns), len(view.Segments)
	summary.CostUSD.AlwaysBest, summary.CostUSD.CurrentMix = summary.CostUSD.Actual, summary.CostUSD.Actual
	summary.FirstAt = records[0].Timestamp.UTC().Format(time.RFC3339)
	summary.LastAt = records[len(records)-1].Timestamp.UTC().Format(time.RFC3339)
	ttl := 2 * time.Hour
	if r.Config != nil {
		ttl = r.Config.RouterLearning.Protection.EffectiveSessionPolicy().TTL
	}
	summary.Live = time.Since(records[len(records)-1].Timestamp) < ttl
	view.Summary = summary
	return view
}

// routingMemoryTurn is one user turn: its first record's policy decision,
// and the requests, step and spend of its records. The tool results and
// tests of a turn's loop are what the next turn's decision read.
func (r *OpenAIRouter) routingMemoryTurn(index int, group []routerreplay.RoutingRecord, traces []*sessionpolicy.Trace, lastAt time.Time) routerreplay.RoutingMemoryTurn {
	first := group[0]
	turn := routerreplay.RoutingMemoryTurn{
		Turn: index + 1, At: first.Timestamp.UTC().Format(time.RFC3339), SegmentID: 1,
		Continuity: map[string]float64{}, Feedback: map[string]float64{}, Type: first.Decision,
		Source: sessionpolicy.SourceUnrecorded, Utilities: map[string]routerreplay.RoutingMemoryUtility{},
		Step:     routerreplay.RoutingMemoryStep{Model: first.SelectedModel, Effort: first.ReasoningEffort},
		Requests: len(group), Deterministic: routerreplay.RoutingMemoryDeterministic{Test: "none"},
		Cache: routerreplay.RoutingMemoryTurnCache{TTLSeconds: routingMemoryCacheTTL, Curve: [][2]float64{}}, ReplayIDs: []string{},
	}
	if !lastAt.IsZero() {
		turn.GapSeconds = first.Timestamp.Sub(lastAt).Seconds()
		turn.Cache.LastWriteAt = lastAt.UTC().Format(time.RFC3339)
	}
	for _, record := range group {
		if len(turn.ReplayIDs) < 20 {
			turn.ReplayIDs = append(turn.ReplayIDs, record.ID)
		}
	}
	turn.Cost = r.routingMemoryCost(first.SelectedModel, group)
	turn.HeldRequests, turn.Failover = routingMemoryHeldRequests(group), routingMemoryFailover(group)
	turn.UnscoredReason = routingMemoryUnscoredReason(first, traces[index])
	if trace := traces[index]; trace != nil {
		if trace.Segment > 0 {
			turn.SegmentID = trace.Segment
		}
		turn.Continuity, turn.Feedback = nonNilDistribution(trace.Continuity), nonNilDistribution(trace.Feedback)
		turn.Source = sessionpolicy.SourceSystemOne
		if trace.Fallback {
			turn.Source, turn.FallbackCause = sessionpolicy.SourceFallback, trace.FallbackCause
		}
		for _, distribution := range []map[string]float64{trace.Continuity, trace.Feedback} {
			for _, p := range distribution {
				turn.Confidence = max(turn.Confidence, p)
			}
		}
		turn.Complexity, turn.Pace, turn.Chosen, turn.Margin = trace.Complexity, trace.Pace, trace.Chosen, trace.Margin
		if trace.Rule != "" {
			rule := trace.Rule
			turn.RuleFired = &rule
		}
		for action, terms := range trace.Actions {
			turn.Utilities[action] = routerreplay.RoutingMemoryUtility{
				U: terms.U, Quality: terms.Quality, Tokens: terms.Tokens,
				Cache: terms.Cache, Latency: terms.Latency, Friction: terms.Friction, Hysteresis: terms.Hysteresis,
			}
		}
		turn.Cache.PrefixTokens, turn.Cache.PWarm = trace.Evidence.Prefix, trace.Evidence.PWarm
		turn.Cache.Curve = [][2]float64{{0, trace.Evidence.PWarm}, {routingMemoryCacheTTL - 1, trace.Evidence.PWarm}, {routingMemoryCacheTTL, 0}}
	}
	if index+1 < len(traces) && traces[index+1] != nil {
		evidence := traces[index+1].Evidence
		turn.Deterministic = routerreplay.RoutingMemoryDeterministic{
			ToolResults: evidence.ToolResults, ToolFailures: evidence.ToolFailures,
			Test: testOrNone(evidence.Test), Retry: evidence.Retried, Interrupt: evidence.Interrupted,
		}
	}
	return turn
}

func nonNilDistribution(distribution map[string]float64) map[string]float64 {
	if distribution == nil {
		return map[string]float64{}
	}
	return distribution
}

func testOrNone(test string) string {
	if test == "" {
		return "none"
	}
	return test
}

// routingMemoryOutcome is how turn index's answer went: what the next turn
// said and did about it, or the end of the session.
func routingMemoryOutcome(turns []routerreplay.RoutingMemoryTurn, index int) *routerreplay.RoutingMemoryOutcome {
	outcome := &routerreplay.RoutingMemoryOutcome{
		ToolFailures: turns[index].Deterministic.ToolFailures, Test: turns[index].Deterministic.Test,
		Retry: turns[index].Deterministic.Retry, Interrupt: turns[index].Deterministic.Interrupt, SessionEnd: index == len(turns)-1,
	}
	if index+1 < len(turns) {
		best, bestP := "", 0.0
		for label, p := range turns[index+1].Feedback {
			if p > bestP || (p == bestP && label < best) {
				best, bestP = label, p
			}
		}
		if best != "" {
			outcome.Feedback = &best
		}
	}
	return outcome
}

// routingMemoryCost prices a turn's tokens at model's prices. Without them,
// the records' own costs are the total, unsplit.
func (r *OpenAIRouter) routingMemoryCost(model string, group []routerreplay.RoutingRecord) routerreplay.RoutingMemoryTurnCost {
	pricing := r.sessionTurnPricing(model)
	write := pricing.PromptPer1M
	if pricing.CacheWritePer1M != nil {
		write = *pricing.CacheWritePer1M
	}
	var cost routerreplay.RoutingMemoryTurnCost
	var served float64
	for _, record := range group {
		// A response-cache hit recorded its own cost, often zero: re-pricing
		// its tokens would charge a call no provider made.
		if record.FromCache {
			if record.ActualCost != nil {
				served += *record.ActualCost
			}
			continue
		}
		prompt, cached, written, output := replayTokens(record.PromptTokens), replayTokens(record.CachedPromptTokens), replayTokens(record.CacheWriteTokens), replayTokens(record.CompletionTokens)
		cost.Uncached += float64(max(prompt-cached-written, 0)) * pricing.PromptPer1M / 1e6
		cost.CacheRead += float64(cached) * pricing.CachedInputPer1M / 1e6
		cost.CacheWrite += float64(written) * write / 1e6
		cost.Output += float64(output) * pricing.CompletionPer1M / 1e6
	}
	cost.Total = cost.Uncached + cost.CacheRead + cost.CacheWrite + cost.Output + served
	if pricing.PromptPer1M == 0 && pricing.CompletionPer1M == 0 {
		for _, record := range group {
			if record.ActualCost != nil && !record.FromCache {
				cost.Total += *record.ActualCost
			}
		}
	}
	return cost
}

func replayTokens(value *int) int {
	if value == nil {
		return 0
	}
	return *value
}

func addRoutingMemoryTransition(transitions []routerreplay.RoutingMemoryTransition, from, to routerreplay.RoutingMemoryStep) []routerreplay.RoutingMemoryTransition {
	for index := range transitions {
		if transitions[index].From == from && transitions[index].To == to {
			transitions[index].Count++
			return transitions
		}
	}
	return append(transitions, routerreplay.RoutingMemoryTransition{From: from, To: to, Count: 1})
}

func addRoutingMemorySegment(segments map[int]*routerreplay.RoutingMemorySegment, turn routerreplay.RoutingMemoryTurn, trace *sessionpolicy.Trace, index int, earlier []routerreplay.RoutingMemoryTurn) {
	segment := segments[turn.SegmentID]
	if segment == nil {
		segment = &routerreplay.RoutingMemorySegment{
			ID: turn.SegmentID, Type: turn.Type, OpenedTurn: turn.Turn, Status: "open",
			ModelSteps: []routerreplay.RoutingMemoryStep{}, ReturnsFrom: []int{},
		}
		segments[turn.SegmentID] = segment
	} else if index > 0 && earlier[index-1].SegmentID != turn.SegmentID && !slices.Contains(segment.ReturnsFrom, earlier[index-1].SegmentID) {
		segment.ReturnsFrom = append(segment.ReturnsFrom, earlier[index-1].SegmentID)
	}
	segment.LastTurn = turn.Turn
	segment.Turns++
	if !slices.Contains(segment.ModelSteps, turn.Step) {
		segment.ModelSteps = append(segment.ModelSteps, turn.Step)
	}
	if trace != nil {
		segment.OpenerResolvedLast = trace.OpenerResolved
	}
}

// routingMemoryFleet aggregates the window's sessions by harness or recipe.
func (r *OpenAIRouter) routingMemoryFleet(ctx context.Context, window routingMemoryWindow, groupBy string) *ext_proc.ProcessingResponse {
	views, info, err := r.routingMemoryViews(ctx, window)
	if err != nil {
		return r.routingMemoryReadError(err)
	}
	fleet := routerreplay.RoutingMemoryFleetView{
		Stickiness: []routerreplay.RoutingMemoryStickiness{}, Switching: []routerreplay.RoutingMemorySwitching{},
		Calibration: []routerreplay.RoutingMemoryCalibration{}, Regret: []routerreplay.RoutingMemoryRegret{},
		RoutingMemoryScanInfo: info,
	}
	bins := []struct {
		name     string
		low, top int
	}{{"1", 1, 1}, {"2-5", 2, 5}, {"6-20", 6, 20}, {"21+", 21, 1 << 30}}
	savings := make([][]float64, len(bins))
	type rates struct{ turns, switches, flaps, escalations int }
	groups := map[string]*rates{}
	var calibration [10]struct{ n, negative int }
	turns, recorded, fallbacks, unavailable := 0, 0, 0, 0
	for _, view := range views {
		for index, bin := range bins {
			if view.Summary.Turns >= bin.low && view.Summary.Turns <= bin.top {
				savings[index] = append(savings[index], view.Summary.Cache.SavingsUSD)
			}
		}
		group := view.Summary.Harness
		if groupBy == "recipe" {
			group = view.Summary.Recipe
		}
		if groups[group] == nil {
			groups[group] = &rates{}
		}
		groups[group].turns += view.Summary.Turns
		groups[group].switches += view.Summary.Switches
		groups[group].flaps += view.Summary.Flaps
		groups[group].escalations += view.Summary.Escalations
		turns += view.Summary.Turns
		recorded += view.Summary.Recorded
		fallbacks += view.Summary.Fallbacks
		unavailable += view.Summary.Unavailable
		// A negative answer about a turn, against what its tools showed.
		for index := 1; index < len(view.Turns); index++ {
			p := view.Turns[index].Feedback["negative-explicit"] + view.Turns[index].Feedback["negative-implicit"]
			if len(view.Turns[index].Feedback) == 0 {
				continue
			}
			bin := min(int(p*10), 9)
			calibration[bin].n++
			judged := view.Turns[index-1].Deterministic
			if judged.ToolFailures > 0 || judged.Test == "fail" || judged.Retry || judged.Interrupt {
				calibration[bin].negative++
			}
		}
	}
	for index, bin := range bins {
		values := savings[index]
		sort.Float64s(values)
		stickiness := routerreplay.RoutingMemoryStickiness{TurnsBin: bin.name, Sessions: len(values)}
		if len(values) > 0 {
			stickiness.SavingsP50, stickiness.SavingsP90 = values[len(values)/2], values[min(len(values)-1, len(values)*9/10)]
		}
		fleet.Stickiness = append(fleet.Stickiness, stickiness)
	}
	names := make([]string, 0, len(groups))
	for name := range groups {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		g := groups[name]
		per := float64(max(g.turns, 1))
		fleet.Switching = append(fleet.Switching, routerreplay.RoutingMemorySwitching{
			Group:      name,
			SwitchRate: float64(g.switches) / per, FlapRate: float64(g.flaps) / per, EscalationsRate: float64(g.escalations) / per,
		})
	}
	for bin, counts := range calibration {
		if counts.n == 0 {
			continue
		}
		fleet.Calibration = append(fleet.Calibration, routerreplay.RoutingMemoryCalibration{
			Answer: "feedback",
			BinLo:  float64(bin) / 10, BinHi: float64(bin+1) / 10, N: counts.n, ObservedNegativeRate: float64(counts.negative) / float64(counts.n),
		})
	}
	// The rates are of the turns the session policy recorded: a turn it
	// recorded nothing for has no answers to fall back from.
	fleet.RecordedTurns, fleet.UnrecordedTurns = recorded, turns-recorded
	if recorded > 0 {
		fleet.FallbacksRate = float64(fallbacks) / float64(recorded)
		fleet.UnavailableRate = float64(unavailable) / float64(recorded)
	}
	return r.createJSONResponse(200, fleet)
}
