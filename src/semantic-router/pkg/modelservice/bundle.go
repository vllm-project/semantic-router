package modelservice

import (
	"context"
	"errors"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/admission"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/api"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// DefaultBundleWindow caps how long a parked classify, embeddings or rerank
// call waits for the other participants of its bundle. Decisions calls never
// wait on a timer.
const DefaultBundleWindow = 2 * time.Millisecond

type bundleKey struct{}

type participantKey struct{}

// Bundle coalesces the runtime calls of one request stage into one
// /v1/bundle call per runtime process, or several when the stage has more
// calls than the process takes in one bundle. Classify calls that differ only
// in their inputs share one task, and the questions a stage asks one served
// model share one decisions task (see fuse and fuseDecisions). The questions
// to a remote deployment (a systemone one) share one System One call of their
// own, sent the same way.
//
// The goroutines of the stage Join the bundle. A runtime call made with the
// bundle's context parks in it, and each caller gets its own result.
//
// Decisions calls are sent per deployment, and never on a timer. A
// participant that declares the deployments it asks (JoinAsking) is an asker
// of each of them; one that joins without declaring (Join) may ask any. A
// deployment's questions are sent once every asker of it has asked (is parked
// on a decisions call, to it or to another deployment, or waits for
// admission), is fanning out, or has left, and every undeclared participant
// is blocked on a call or has left. So a stage asks a deployment its
// questions in one call whatever the timing of its participants, and that
// call never waits for a declared participant that does not ask it. A
// participant asks each deployment once, before any other runtime call. Once
// its questions are sent, a caller waits for them until the latest deadline
// of the exchange that carries them: the stage waits for that exchange anyway.
// A caller whose context is cancelled stops waiting at once.
//
// A guard window (Request.Window) is sent with the deployment's other
// questions but in an exchange of its own, with the other calls about the
// same window, so each window's answers come back as soon as it is read and a
// deadline leaves the windows read so far answered. At most the windows'
// parallel bound of them are in flight per deployment, the lowest rank first;
// a window none of whose callers still waits is not sent.
//
// Other calls are sent when no participant can still add one (every one is
// blocked on a call or on its own fan-out, or has left), or once the window
// since the first of them parked has passed. Their callers stop waiting at
// their own deadline, and the task carries the latest of them.
type Bundle struct {
	base    context.Context
	window  time.Duration
	mu      sync.Mutex
	active  int
	blocked int
	// open counts the participants that declared no deployment, and
	// openBlocked those of them that are blocked.
	open        int
	openBlocked int
	// askers counts per deployment the participants that may ask it, not
	// counting one while it fans out; asked counts those that have asked.
	askers  map[string]int
	asked   map[string]int
	pending map[*Client][]*bundleCall
	first   time.Time
	timer   *time.Timer
	// questions holds the parked decisions calls by deployment, and since
	// the first of them has waited.
	questions map[string][]*bundleCall
	since     map[string]time.Time
	// decisionCalls counts the decisions tasks sent per deployment.
	decisionCalls map[string]int
	// windows holds each deployment's guard windows not yet sent, in reading
	// order, and reading counts those in flight.
	windows map[string][]windowSend
	reading map[string]int
	seq     int
	flushes int
}

// windowSend is a guard window's task and where it goes: a runtime process,
// or a remote deployment.
type windowSend struct {
	task   *bundleTask
	client *Client
	remote remoteTarget
}

type bundleCall struct {
	ctx    context.Context
	client *Client
	task   api.BundleTask
	done   chan struct{}
	result api.BundleResult
	timing exchangeTiming
	err    error
	// carrier is the context of the exchange that sends the call.
	carrier context.Context
	// decision is set for a decisions call, and sent is closed once the call
	// is sent.
	decision *decisionCall
	sent     chan struct{}
	// remote is set for a decisions call to a deployment the model runtime
	// does not serve, which answers it instead of client.
	remote remoteTarget
}

// remoteTarget is a deployment outside the model runtime, a remote System
// One API, that answers a stage's fused decisions tasks to it.
type remoteTarget interface {
	// send answers the task in one exchange, or two when the first fails
	// on one named question, and delivers every call's answers.
	send(ctx context.Context, task *bundleTask)
}

// decisionCall is a decisions call parked in a bundle: the request it asks,
// the served model's result cache (nil when caching is off), the deployment
// its cache metrics count against, and, once answered, its own answers.
type decisionCall struct {
	request          Request
	cache            *resultCache
	failoverDeadline time.Time
	deployment       string
	response         Response
	wire             wireBytes
}

// participant is how one participant's calls count in its bundle: as an
// asker of the deployments it declared.
type participant struct {
	bundle      *Bundle
	deployments []string
}

// WithBundle returns a context whose runtime calls are bundled, and the bundle.
// A window of zero or less uses DefaultBundleWindow.
func WithBundle(ctx context.Context, window time.Duration) (context.Context, *Bundle) {
	if window <= 0 {
		window = DefaultBundleWindow
	}
	bundle := &Bundle{
		base: ctx, window: window, pending: make(map[*Client][]*bundleCall),
		askers: make(map[string]int), asked: make(map[string]int),
		questions: make(map[string][]*bundleCall), since: make(map[string]time.Time), decisionCalls: make(map[string]int),
		windows: make(map[string][]windowSend), reading: make(map[string]int),
	}
	ctx = context.WithValue(ctx, bundleKey{}, bundle)
	return admission.WithWaiter(ctx, func() func() { return bundle.waiting(nil) }), bundle
}

func bundleFrom(ctx context.Context) *Bundle {
	bundle, _ := ctx.Value(bundleKey{}).(*Bundle)
	return bundle
}

// Unbundled is ctx without its bundle: a call made with it goes out on its
// own, as the probe of an overloaded decision runtime does, while its caller
// stays a participant of the bundle.
func Unbundled(ctx context.Context) context.Context {
	if bundleFrom(ctx) == nil {
		return ctx
	}
	return admission.WithWaiter(context.WithValue(ctx, bundleKey{}, (*Bundle)(nil)), nil)
}

// InBundle reports whether runtime calls made with ctx park in a bundle.
func InBundle(ctx context.Context) bool {
	return bundleFrom(ctx) != nil
}

type ownDecisionDeadlineKey struct{}

// WithOwnDecisionDeadline makes a decision caller stop at its own deadline
// even when its shared exchange continues for longer-lived callers. A
// failover attempt needs the remaining caller budget for another deployment.
func WithOwnDecisionDeadline(ctx context.Context) context.Context {
	return context.WithValue(ctx, ownDecisionDeadlineKey{}, true)
}

// participantOf returns the declared participant whose context ctx is, or
// nil for an undeclared one.
func (b *Bundle) participantOf(ctx context.Context) *participant {
	p, _ := ctx.Value(participantKey{}).(*participant)
	if p == nil || p.bundle != b {
		return nil
	}
	return p
}

// Join adds a participant that may ask any deployment; call the returned
// function when it has finished.
func (b *Bundle) Join() (leave func()) {
	b.mu.Lock()
	b.enterLocked(nil, 1)
	b.mu.Unlock()
	return b.leaver(nil)
}

// JoinAsking adds a participant that asks only the given deployments (none
// for one that asks no decision model) and returns the context its calls use
// and the function to call when it has finished.
func (b *Bundle) JoinAsking(ctx context.Context, deployments ...string) (context.Context, func()) {
	deployments = slices.Clone(deployments)
	slices.Sort(deployments)
	p := &participant{bundle: b, deployments: slices.Compact(deployments)}
	b.mu.Lock()
	b.enterLocked(p, 1)
	b.mu.Unlock()
	ctx = context.WithValue(ctx, participantKey{}, p)
	return admission.WithWaiter(ctx, func() func() { return b.waiting(p) }), b.leaver(p)
}

func (b *Bundle) leaver(p *participant) func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			b.mu.Lock()
			b.enterLocked(p, -1)
			b.sendReadyLocked()
			b.mu.Unlock()
		})
	}
}

// enterLocked adds n participants like p (removes them for a negative n).
func (b *Bundle) enterLocked(p *participant, n int) {
	b.active += n
	if p == nil {
		b.open += n
		return
	}
	for _, deployment := range p.deployments {
		b.askers[deployment] += n
	}
}

// blockLocked marks a participant like p blocked (unblocked for a negative
// n); asked says whether a declared one has asked by it: it parked a
// decisions call or waits for admission.
func (b *Bundle) blockLocked(p *participant, asked bool, n int) {
	b.blocked += n
	if p == nil {
		b.openBlocked += n
		return
	}
	if asked {
		for _, deployment := range p.deployments {
			b.asked[deployment] += n
		}
	}
}

// fanLocked marks a participant like p fanning out (back from it for a
// negative n): it is blocked, and its work asks in its place.
func (b *Bundle) fanLocked(p *participant, n int) {
	b.blocked += n
	if p == nil {
		b.openBlocked += n
		return
	}
	for _, deployment := range p.deployments {
		b.askers[deployment] -= n
	}
}

// waiting counts a participant like p as blocked while it waits for an
// admission slot, which a call parked in the bundle may hold.
func (b *Bundle) waiting(p *participant) func() {
	b.mu.Lock()
	b.blockLocked(p, true, 1)
	b.sendReadyLocked()
	b.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			b.mu.Lock()
			b.blockLocked(p, true, -1)
			b.mu.Unlock()
		})
	}
}

// Await counts the caller of ctx as asked and blocked in its bundle while it
// waits for an exchange the bundle does not carry, so the bundle sends the
// stage's other calls without waiting for it. Call the returned function when
// the exchange ends.
func Await(ctx context.Context) func() {
	bundle := bundleFrom(ctx)
	if bundle == nil {
		return func() {}
	}
	return bundle.waiting(bundle.participantOf(ctx))
}

// Pause counts the caller of ctx as blocked in its bundle, but not as asked,
// while it waits before asking again, as a call the decision runtime refused
// as overloaded does: the bundle sends the stage's other work meanwhile, and
// keeps the questions to the caller's deployments for the call it makes next,
// so they travel together again. A caller that may ask any deployment counts
// as asked as well, as it does while it waits for an admission slot. Call the
// returned function when the wait ends.
func Pause(ctx context.Context) func() {
	bundle := bundleFrom(ctx)
	if bundle == nil {
		return func() {}
	}
	p := bundle.participantOf(ctx)
	bundle.mu.Lock()
	bundle.blockLocked(p, false, 1)
	bundle.sendReadyLocked()
	bundle.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			bundle.mu.Lock()
			bundle.blockLocked(p, false, -1)
			bundle.mu.Unlock()
		})
	}
}

// Fan runs work(i) for every i in [0, n) in its own goroutine, each a
// participant of the context's bundle like the caller, and waits for all of
// them. While it waits, the caller cannot add a call, so it counts as blocked,
// and as an asker its work asks in its place.
func Fan(ctx context.Context, n int, work func(i int)) {
	bundle := bundleFrom(ctx)
	if n <= 0 {
		return
	}
	var p *participant
	if bundle != nil {
		p = bundle.participantOf(ctx)
		bundle.mu.Lock()
		bundle.enterLocked(p, n)
		bundle.fanLocked(p, 1)
		bundle.mu.Unlock()
	}
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if bundle != nil {
				defer bundle.leaver(p)()
			}
			work(i)
		}(i)
	}
	wg.Wait()
	if bundle != nil {
		bundle.mu.Lock()
		bundle.fanLocked(p, -1)
		bundle.mu.Unlock()
	}
}

// FanStates runs work for each of n states as participants of the context's
// bundle, so that one call carries them all; a caller without a bundle gets
// one of its own.
func FanStates(ctx context.Context, n int, work func(ctx context.Context, i int)) {
	if InBundle(ctx) {
		Fan(ctx, n, func(i int) { work(ctx, i) })
		return
	}
	stage, bundle := WithBundle(ctx, 0)
	leave := bundle.Join()
	defer leave()
	Fan(stage, n, func(i int) { work(stage, i) })
}

// Flushes reports how many times the bundle has sent calls (tests, metrics).
func (b *Bundle) Flushes() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.flushes
}

func (b *Bundle) submit(ctx context.Context, client *Client, task api.BundleTask) (api.BundleResult, exchangeTiming, error) {
	call := &bundleCall{ctx: ctx, task: task, done: make(chan struct{})}
	if err := b.park(client, call); err != nil {
		return api.BundleResult{}, exchangeTiming{}, err
	}
	return call.result, call.timing, call.err
}

// decide parks a decisions call and returns its own answers.
func (b *Bundle) decide(ctx context.Context, client *Client, decision *decisionCall, body api.DecisionRequest) (Response, exchangeTiming, error) {
	// Hash attachments here, and not under the bundle's lock when it is sent.
	decision.request.mediaKey()
	call := &bundleCall{ctx: ctx, task: api.BundleTask{Decisions: &body}, done: make(chan struct{}), decision: decision, sent: make(chan struct{})}
	if err := b.park(client, call); err != nil {
		return Response{}, exchangeTiming{}, err
	}
	return decision.response, call.timing, call.err
}

// decideRemote parks a decisions call to a remote deployment: it travels with
// the stage's other questions to that deployment, local signals' and decision
// signals' alike, once all of its askers have asked.
func (b *Bundle) decideRemote(ctx context.Context, target remoteTarget, decision *decisionCall, body api.DecisionRequest) (Response, error) {
	call := &bundleCall{ctx: ctx, task: api.BundleTask{Decisions: &body}, done: make(chan struct{}), decision: decision, sent: make(chan struct{}), remote: target}
	if err := b.park(nil, call); err != nil {
		return Response{}, err
	}
	return decision.response, call.err
}

// park adds a call to the bundle and waits until it is answered or its
// caller stops waiting.
func (b *Bundle) park(client *Client, call *bundleCall) error {
	p := b.participantOf(call.ctx)
	asks := call.decision != nil
	b.mu.Lock()
	b.seq++
	call.task.Id = strconv.Itoa(b.seq)
	call.client = client
	if asks {
		deployment := call.decision.deployment
		if len(b.questions[deployment]) == 0 {
			b.since[deployment] = time.Now()
		}
		b.questions[deployment] = append(b.questions[deployment], call)
	} else {
		if len(b.pending) == 0 {
			b.first = time.Now()
		}
		b.pending[client] = append(b.pending[client], call)
	}
	b.blockLocked(p, asks, 1)
	b.sendReadyLocked()
	if len(b.pending) > 0 && b.timer == nil {
		b.timer = time.AfterFunc(b.window, b.flushOnTimer)
	}
	b.mu.Unlock()
	defer func() {
		b.mu.Lock()
		b.blockLocked(p, asks, -1)
		b.mu.Unlock()
	}()
	return call.wait()
}

// wait returns once the call is answered or its caller stops waiting: at its
// own deadline until the call is sent and, for a decisions call, at the
// deadline of the exchange that carries it once it is.
func (c *bundleCall) wait() error {
	select {
	case <-c.done:
		return c.answered()
	case <-c.sent:
		return c.waitCarrier()
	case <-c.ctx.Done():
	}
	select {
	case <-c.done:
		return c.answered()
	case <-c.sent:
		return c.waitCarrier()
	default:
		return c.ctx.Err()
	}
}

// waitCarrier waits for a sent call until the exchange that carries it ends,
// or until its caller gives up on it: a cancelled caller, or one that set
// WithOwnDecisionDeadline and reached its deadline, waits no longer.
func (c *bundleCall) waitCarrier() error {
	select {
	case <-c.done:
		return c.answered()
	case <-c.carrier.Done():
	case <-c.ctx.Done():
		if errors.Is(c.ctx.Err(), context.Canceled) || c.ctx.Value(ownDecisionDeadlineKey{}) == true {
			return c.ctx.Err()
		}
		select {
		case <-c.done:
			return c.answered()
		case <-c.carrier.Done():
		}
	}
	select {
	case <-c.done:
		return c.answered()
	default:
		if c.cutShort() {
			return c.ownDeadline()
		}
		return c.carrier.Err()
	}
}

// answered returns nil once the call is answered, with its own error if it
// has one; a call its exchange's deadline cut short fails at its caller's.
func (c *bundleCall) answered() error {
	if c.err != nil && c.cutShort() {
		return c.ownDeadline()
	}
	return nil
}

// cutShort reports whether the deadline of the exchange that sent the call
// has passed for a caller with a deadline of its own.
func (c *bundleCall) cutShort() bool {
	_, bounded := c.ctx.Deadline()
	return bounded && c.carrier != nil && errors.Is(c.carrier.Err(), context.DeadlineExceeded)
}

// ownDeadline fails the call with its caller's deadline, which is never later
// than its exchange's: it returns once the caller's own context says so, so
// the caller reads the error as its own deadline.
func (c *bundleCall) ownDeadline() error {
	<-c.ctx.Done()
	return c.ctx.Err()
}

// sendReadyLocked sends the calls whose senders are ready: the other calls
// when no participant is still running, and each deployment's questions once
// all of its askers have asked.
func (b *Bundle) sendReadyLocked() {
	others := len(b.pending) > 0 && b.blocked >= b.active
	var deployments []string
	if b.openBlocked >= b.open {
		for deployment, calls := range b.questions {
			if len(calls) > 0 && b.asked[deployment] >= b.askers[deployment] {
				deployments = append(deployments, deployment)
			}
		}
	}
	if others || len(deployments) > 0 {
		slices.Sort(deployments)
		b.sendLocked(others, deployments)
	}
}

func (b *Bundle) flushOnTimer() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.timer = nil
	if len(b.pending) > 0 {
		b.sendLocked(true, nil)
	}
}

// sendLocked sends the pending other calls (when others is set) and the
// questions to the given deployments; the caller holds b.mu.
func (b *Bundle) sendLocked(others bool, deployments []string) {
	byClient := make(map[*Client][]*bundleTask)
	var order []*Client
	add := func(client *Client, tasks ...*bundleTask) {
		if _, seen := byClient[client]; !seen {
			order = append(order, client)
		}
		byClient[client] = append(byClient[client], tasks...)
	}
	if others {
		if b.timer != nil {
			b.timer.Stop()
			b.timer = nil
		}
		bundleWait.Observe(time.Since(b.first).Seconds())
		for client, calls := range b.pending {
			add(client, fuse(client, calls)...)
		}
		b.pending = make(map[*Client][]*bundleCall)
	}
	questions := make(map[*Client][]*bundleCall)
	remote := make(map[remoteTarget][]*bundleCall)
	var asked []*Client
	var remotes []remoteTarget
	for _, deployment := range deployments {
		questionWait.Observe(time.Since(b.since[deployment]).Seconds())
		for _, call := range b.questions[deployment] {
			if call.remote != nil {
				if _, seen := remote[call.remote]; !seen {
					remotes = append(remotes, call.remote)
				}
				remote[call.remote] = append(remote[call.remote], call)
				continue
			}
			if _, seen := questions[call.client]; !seen {
				asked = append(asked, call.client)
			}
			questions[call.client] = append(questions[call.client], call)
		}
		delete(b.questions, deployment)
		delete(b.since, deployment)
	}
	for _, client := range asked {
		// The runtime runs each state of a task as a job of its own, so a
		// task has at most as many states as one bundle has tasks.
		for _, task := range fuseDecisions(int(client.bundleTasks.Load()), questions[client]) {
			if task.decision.window {
				b.queueWindowLocked(windowSend{task: task, client: client})
				continue
			}
			b.countLocked(task)
			add(client, task)
		}
	}
	for _, target := range remotes {
		b.sendRemoteLocked(target, remote[target])
	}
	b.flushes++
	for _, client := range order {
		tasks := answerCached(byClient[client])
		limit := max(1, int(client.bundleTasks.Load()))
		for len(tasks) > 0 {
			part := tasks[:min(len(tasks), limit)]
			tasks = tasks[len(part):]
			ctx, cancel := b.carrier(part)
			for _, task := range part {
				for _, call := range task.calls {
					call.carrier = ctx
					if call.sent != nil {
						close(call.sent)
					}
				}
			}
			go b.send(ctx, cancel, client, part)
		}
	}
	b.readWindowsLocked()
}

// queueWindowLocked adds a guard window to its deployment's windows not yet
// sent, after those of a lower or equal rank.
func (b *Bundle) queueWindowLocked(window windowSend) {
	deployment := window.task.calls[0].decision.deployment
	queue := b.windows[deployment]
	at := len(queue)
	for at > 0 && queue[at-1].task.windowRank() > window.task.windowRank() {
		at--
	}
	b.windows[deployment] = slices.Insert(queue, at, window)
}

// readWindowsLocked sends each deployment's queued windows, the lowest rank
// first, while fewer than their parallel bound are in flight; a window none
// of whose callers still waits is dropped.
func (b *Bundle) readWindowsLocked() {
	for deployment, queue := range b.windows {
		for len(queue) > 0 && b.reading[deployment] < queue[0].task.windowParallel() {
			next := queue[0]
			queue = queue[1:]
			if next.task.awaited() {
				b.sendWindowLocked(deployment, next)
			}
		}
		if len(queue) == 0 {
			delete(b.windows, deployment)
		} else {
			b.windows[deployment] = queue
		}
	}
}

// sendWindowLocked sends one window in an exchange of its own, which lasts
// as long as its latest caller waits, and reads the next queued window of
// the deployment once it ends.
func (b *Bundle) sendWindowLocked(deployment string, window windowSend) {
	tasks := []*bundleTask{window.task}
	if window.remote == nil {
		tasks = answerCached(tasks)
		if len(tasks) == 0 {
			return
		}
	}
	b.reading[deployment]++
	ctx, cancel := b.carrier(tasks)
	for _, call := range window.task.calls {
		call.carrier = ctx
		close(call.sent)
	}
	go func() {
		if window.remote != nil {
			window.remote.send(ctx, window.task)
			cancel()
		} else {
			b.send(ctx, cancel, window.client, tasks)
		}
		b.mu.Lock()
		defer b.mu.Unlock()
		b.reading[deployment]--
		b.readWindowsLocked()
	}()
}

// windowRank is the reading rank of a window task, its calls' lowest.
func (t *bundleTask) windowRank() int {
	rank := 0
	for _, call := range t.calls {
		if window := call.decision.request.Window; rank == 0 || window < rank {
			rank = window
		}
	}
	return rank
}

// windowParallel is how many windows of its deployment a window task lets be
// in flight: its calls' highest bound.
func (t *bundleTask) windowParallel() int {
	parallel := 0
	for _, call := range t.calls {
		parallel = max(parallel, call.decision.request.Parallel)
	}
	if parallel <= 0 {
		return DefaultWindowParallel
	}
	return parallel
}

// awaited reports whether a caller of the task still waits for its answers.
func (t *bundleTask) awaited() bool {
	return slices.ContainsFunc(t.calls, func(call *bundleCall) bool { return call.ctx.Err() == nil })
}

// sendRemoteLocked sends a remote deployment's parked questions: one
// exchange per fused task, each in a context that lasts as long as the
// latest of its callers waits. Every state of the stage's calls but the
// guard windows may join one task; the windows queue for exchanges of their
// own.
func (b *Bundle) sendRemoteLocked(target remoteTarget, calls []*bundleCall) {
	var tasks []*bundleTask
	for _, task := range fuseDecisions(len(calls), calls) {
		if task.decision.window {
			b.queueWindowLocked(windowSend{task: task, remote: target})
			continue
		}
		b.countLocked(task)
		tasks = append(tasks, task)
	}
	for _, task := range tasks {
		ctx, cancel := b.carrier([]*bundleTask{task})
		for _, call := range task.calls {
			call.carrier = ctx
			close(call.sent)
		}
		go func(task *bundleTask) {
			defer cancel()
			target.send(ctx, task)
		}(task)
	}
}

// countLocked counts a decisions task against each deployment it asks: a
// stage's first call to a deployment, or a later one, which means the
// stage's questions to it did not all travel in one call.
func (b *Bundle) countLocked(task *bundleTask) {
	if task.decision == nil {
		return
	}
	var deployments []string
	for _, call := range task.calls {
		deployments = append(deployments, call.decision.deployment)
	}
	slices.Sort(deployments)
	for _, deployment := range slices.Compact(deployments) {
		b.decisionCalls[deployment]++
		if b.decisionCalls[deployment] == 1 {
			stageDecisionCalls.WithLabelValues(deployment, "first").Inc()
			continue
		}
		stageDecisionCalls.WithLabelValues(deployment, "later").Inc()
		logging.ComponentDebugEvent("model_runtime", "stage_decisions_split", map[string]interface{}{
			"deployment": deployment, "call": b.decisionCalls[deployment],
		})
	}
}

// carrier is the context of one /v1/bundle exchange: it lasts as long as the
// latest of its callers waits (no deadline if one of them sets none).
func (b *Bundle) carrier(tasks []*bundleTask) (context.Context, context.CancelFunc) {
	var latest time.Time
	for _, task := range tasks {
		for _, call := range task.calls {
			deadline, ok := call.ctx.Deadline()
			if !ok {
				return context.WithCancel(b.base)
			}
			if deadline.After(latest) {
				latest = deadline
			}
		}
	}
	return context.WithDeadline(b.base, latest)
}

// send makes one /v1/bundle call in its exchange's context.
func (b *Bundle) send(ctx context.Context, cancel context.CancelFunc, client *Client, tasks []*bundleTask) {
	defer cancel()
	request := make([]api.BundleTask, len(tasks))
	for index, task := range tasks {
		request[index] = task.task
	}
	bundleTasks.Observe(float64(len(request)))
	results, timing, err := client.sendBundle(ctx, request)
	for index, task := range tasks {
		for _, call := range task.calls {
			call.timing = timing
		}
		switch {
		case err != nil:
			task.answer(api.BundleResult{}, err)
		case results[index].Id != task.task.Id:
			task.answer(api.BundleResult{}, ErrFailed)
		default:
			task.answer(results[index], nil)
		}
	}
}
