package modelservice

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/api"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/decisionmedia"
)

const (
	decisionMediaBodyLimit = 48 << 20
	// liftedMediaBytes is the shortest attachment sent from its own memory; a
	// shorter one is cheaper to encode with the rest of the body.
	liftedMediaBytes = 4096
	// fusedCallBytes is more than a call adds to a body besides its own
	// request: a batch entry's name, the task's ID and the bundle envelope.
	fusedCallBytes = 256
)

// errMediaBody refuses a body before it is sent.
var errMediaBody = fmt.Errorf("%w: decision media request", ErrRejected)

// liftedMediaMark starts the placeholder of a lifted attachment. It never
// leaves the process and no input can contain it, as it is random.
var liftedMediaMark = func() string {
	var nonce [16]byte
	_, _ = rand.Read(nonce[:])
	return "media-" + hex.EncodeToString(nonce[:]) + "-"
}()

func (c *Client) mediaBodyLimit() int {
	limit := int(c.requestBytes.Load())
	if limit <= 0 || limit > decisionMediaBodyLimit {
		return decisionMediaBodyLimit
	}
	return limit
}

func hasDecisionMedia(body *api.DecisionRequest) bool {
	if body == nil {
		return false
	}
	if body.Images != nil || body.Videos != nil {
		return true
	}
	if body.States != nil {
		for _, state := range *body.States {
			if state.Images != nil || state.Videos != nil {
				return true
			}
		}
	}
	return false
}

func bundleHasMedia(tasks []api.BundleTask) bool {
	for _, task := range tasks {
		if hasDecisionMedia(task.Decisions) {
			return true
		}
	}
	return false
}

// mediaBody is an encoded request whose attachments are still the caller's
// strings: the JSON around them, and each of them, in order. Attachments are
// most of such a body, and encoding them would read and copy every byte only
// to write the same bytes.
type mediaBody struct {
	parts []string
	size  int
}

// reader reads the body from its start.
func (b mediaBody) reader() io.Reader {
	readers := make([]io.Reader, len(b.parts))
	for index, part := range b.parts {
		readers[index] = strings.NewReader(part)
	}
	return io.MultiReader(readers...)
}

// describe gives a request the body's length, and a way to send it again on
// another connection, which net/http only knows of bodies in one buffer.
func (b mediaBody) describe(_ context.Context, request *http.Request) error {
	request.ContentLength = int64(b.size)
	request.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(b.reader()), nil }
	return nil
}

// encodeMediaTasks is the body of a bundle that carries attachments.
func (c *Client) encodeMediaTasks(tasks []api.BundleTask) (mediaBody, error) {
	var lifted []string
	light := make([]api.BundleTask, len(tasks))
	for index, task := range tasks {
		if hasDecisionMedia(task.Decisions) {
			task.Decisions = liftMedia(task.Decisions, &lifted)
		}
		light[index] = task
	}
	return c.encodeLifted(api.BundleRequest{Tasks: light}, lifted)
}

// encodeMediaRequest is the body of a decisions request that carries
// attachments.
func (c *Client) encodeMediaRequest(request *api.DecisionRequest) (mediaBody, error) {
	var lifted []string
	return c.encodeLifted(liftMedia(request, &lifted), lifted)
}

// encodeLifted encodes a request and puts the attachments back where their
// placeholders are. It refuses a body over the runtime's byte limit.
func (c *Client) encodeLifted(light any, lifted []string) (mediaBody, error) {
	data, err := json.Marshal(light)
	if err != nil {
		return mediaBody{}, fmt.Errorf("%w: cannot encode it", errMediaBody)
	}
	body := mediaBody{parts: make([]string, 0, 2*len(lifted)+1)}
	add := func(part string) {
		body.parts = append(body.parts, part)
		body.size += len(part)
	}
	rest := string(data)
	for range lifted {
		before, after, found := strings.Cut(rest, liftedMediaMark)
		number, after, closed := strings.Cut(after, `"`)
		index, err := strconv.Atoi(number)
		if !found || !closed || err != nil || index >= len(lifted) {
			return mediaBody{}, fmt.Errorf("%w: cannot place its attachments", errMediaBody)
		}
		add(before)
		add(lifted[index])
		rest = `"` + after
	}
	add(rest)
	if body.size > c.mediaBodyLimit() {
		return mediaBody{}, fmt.Errorf("%w: it exceeds the runtime byte limit", errMediaBody)
	}
	return body, nil
}

// liftMedia is a request with a placeholder for each long attachment, which
// it adds to lifted.
func liftMedia(request *api.DecisionRequest, lifted *[]string) *api.DecisionRequest {
	lift := func(media *[]string) *[]string {
		if media == nil {
			return nil
		}
		light := make([]string, len(*media))
		for index, item := range *media {
			light[index] = item
			if len(item) >= liftedMediaBytes && decisionmedia.PlainJSON(item) {
				light[index] = liftedMediaMark + strconv.Itoa(len(*lifted))
				*lifted = append(*lifted, item)
			}
		}
		return &light
	}
	light := *request
	light.Images, light.Videos = lift(request.Images), lift(request.Videos)
	if request.States != nil {
		states := make(map[string]api.DecisionState, len(*request.States))
		for name, state := range *request.States {
			state.Images, state.Videos = lift(state.Images), lift(state.Videos)
			states[name] = state
		}
		light.States = &states
	}
	return &light
}

// A bundle's envelopes also consume bytes. Split complete tasks rather than
// stripping media after their cache identities have been computed.
func (c *Client) splitMediaBundle(ctx context.Context, tasks []api.BundleTask) ([]api.BundleResult, exchangeTiming, error) {
	mid := len(tasks) / 2
	left, a, err := c.sendBundle(ctx, tasks[:mid])
	if err != nil {
		return nil, a, err
	}
	right, b, err := c.sendBundle(ctx, tasks[mid:])
	if err != nil {
		return nil, b, err
	}
	a.elapsed += b.elapsed
	a.total += b.total
	a.reported = a.reported && b.reported
	for i := range a.phases {
		a.phases[i] += b.phases[i]
	}
	return append(left, right...), a, nil
}

// createBundle sends tasks, with any attachments from the caller's memory.
func (c *Client) createBundle(ctx context.Context, tasks []api.BundleTask) (*api.CreateBundleResponse, error) {
	if !bundleHasMedia(tasks) {
		return c.api.CreateBundleWithResponse(ctx, api.BundleRequest{Tasks: tasks})
	}
	body, err := c.encodeMediaTasks(tasks)
	if err != nil {
		return nil, err
	}
	return c.api.CreateBundleWithBodyWithResponse(ctx, "application/json", body.reader(), body.describe)
}

// createDecisions sends a decisions request, with any attachments from the
// caller's memory.
func (c *Client) createDecisions(ctx context.Context, request *api.DecisionRequest) (*api.CreateDecisionsResponse, error) {
	if !hasDecisionMedia(request) {
		return c.api.CreateDecisionsWithResponse(ctx, *request)
	}
	body, err := c.encodeMediaRequest(request)
	if err != nil {
		return nil, err
	}
	return c.api.CreateDecisionsWithBodyWithResponse(ctx, "application/json", body.reader(), body.describe)
}

// wireBytes are the bytes a decisions call adds to a fused task: about a
// state of its own, and about a state another call of the task brought, which
// then adds only its questions.
type wireBytes struct{ state, questions int }

func decisionWireBytes(body *api.DecisionRequest) wireBytes {
	light := *body
	light.Images, light.Videos, light.Questions = nil, nil, nil
	bytesOf := func(value any) int {
		var counted countingWriter
		if err := json.NewEncoder(&counted).Encode(value); err != nil {
			return decisionMediaBodyLimit
		}
		return int(counted)
	}
	questions := bytesOf(body.Questions) + fusedCallBytes
	state := bytesOf(light) + questions
	for _, media := range []*[]string{body.Images, body.Videos} {
		if media == nil {
			continue
		}
		for _, item := range *media {
			state += len(item) + len(`"",`)
		}
	}
	return wireBytes{state: state, questions: questions}
}

type countingWriter int

func (w *countingWriter) Write(data []byte) (int, error) {
	*w += countingWriter(len(data))
	return len(data), nil
}

// mediaFits reports whether a call can join the task without its body passing
// the runtime's byte limit. A task that cannot take it stays as it is, and the
// call goes to another; sendBundle also bounds the bundle's envelope.
func (t *bundleTask) mediaFits(client *Client, call *bundleCall, text string) bool {
	if !hasDecisionMedia(call.task.Decisions) && !t.decision.hasMedia() {
		return true
	}
	if client == nil {
		return false
	}
	return t.decision.bytesWith(call, text) <= client.mediaBodyLimit()
}

func (d *fusedDecision) hasMedia() bool {
	for _, state := range d.states {
		if len(state.request.Images)+len(state.request.Videos) > 0 {
			return true
		}
	}
	return false
}

// bytesWith is at least the size of the task's body with one more call, for
// attachments that are data URLs, whose JSON encoding is no longer than they are.
func (d *fusedDecision) bytesWith(call *bundleCall, text string) int {
	added := call.decision.wireBytes(call)
	total, shared := 0, false
	for _, state := range d.states {
		shared = shared || state.text == text
		for index, member := range state.calls {
			if size := member.decision.wireBytes(member); index == 0 {
				total += size.state
			} else {
				total += size.questions
			}
		}
	}
	if shared {
		return total + added.questions
	}
	return total + added.state
}

// wireBytes measures the call once: a flush compares it with several tasks.
func (d *decisionCall) wireBytes(call *bundleCall) wireBytes {
	if d.wire == (wireBytes{}) {
		d.wire = decisionWireBytes(call.task.Decisions)
	}
	return d.wire
}
