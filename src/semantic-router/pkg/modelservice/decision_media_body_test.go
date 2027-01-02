package modelservice

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/api"
)

// A lifted body is byte for byte the body encoding/json writes, whatever the
// attachments hold: one that JSON would escape is encoded with the rest.
func TestAMediaBodyIsItsPlainEncoding(t *testing.T) {
	long := "data:image/png;base64," + strings.Repeat("iVBORw0KGgo+/A==", 400)
	for name, media := range map[string][]string{
		"none": {}, "short": {"data:image/png;base64,AAAA"}, "long": {long, long + "AAAA"},
		"escaped": {long + `"`, long + "<", long + ">", long + "&", long + `\\`, long + "\n", long + "\x00", long + "\u2028", long},
	} {
		one := api.DecisionRequest{State: `a "state" <of> media-0`, Images: &media, Videos: &[]string{long}, Questions: map[string]api.Question{}}
		states := map[string]api.DecisionState{
			"10": {State: "b", Images: &media, Questions: map[string]api.Question{}},
			"2":  {State: map[string]string{"k": "v"}, Videos: &media, Questions: map[string]api.Question{}},
		}
		tasks := []api.BundleTask{{Id: "1", Decisions: &one}, {Id: "2"}, {Id: "3", Decisions: &api.DecisionRequest{States: &states}}}
		want, err := json.Marshal(api.BundleRequest{Tasks: tasks})
		if err != nil {
			t.Fatal(err)
		}
		body, err := (&Client{}).encodeMediaTasks(tasks)
		if err != nil {
			t.Fatal(name, err)
		}
		if got, _ := io.ReadAll(body.reader()); !bytes.Equal(got, want) || body.size != len(want) {
			t.Fatalf("%s: the body (%d bytes, said %d) is not its plain encoding (%d bytes)", name, len(got), body.size, len(want))
		}
		if len(media) > 0 && (*one.Images)[0] != media[0] {
			t.Fatal("encoding changed the caller's request")
		}
	}
}

// The bytes fusion counts are never fewer than the fused body has.
func TestFusedMediaBytesAreAnUpperBound(t *testing.T) {
	client := &Client{}
	var calls []*bundleCall
	for index, state := range []string{"a", "a", "b", "a \u2028 <state>", "b", "c"} {
		request := Request{Model: "m", State: state, Images: []string{strings.Repeat("x", 100*index)}, Questions: []Question{choiceQuestion("q" + string(rune('0'+index)))}}
		if state == "a" {
			request.Images = []string{"same"}
		}
		wire, err := encodeDecisionRequest(context.Background(), request)
		if err != nil {
			t.Fatal(err)
		}
		calls = append(calls, &bundleCall{client: client, ctx: context.Background(), task: api.BundleTask{Id: "1", Decisions: &wire}, decision: &decisionCall{request: request}})
	}
	for count := 2; count <= len(calls); count++ {
		tasks := fuseDecisions(64, calls[:count])
		if len(tasks) != 1 {
			t.Fatalf("%d calls made %d tasks", count, len(tasks))
		}
		body, err := client.encodeMediaTasks([]api.BundleTask{tasks[0].task})
		if err != nil {
			t.Fatal(err)
		}
		last := tasks[0].calls[count-1]
		tasks[0].calls = nil
		if bound := tasks[0].decision.bytesWith(last, "another state"); bound < body.size {
			t.Fatalf("%d calls: counted %d bytes for a body of %d", count, bound, body.size)
		}
	}
}

// Identity follows the attachments, not the identity a request was given.
func TestAStaleMediaIdentityIsNotUsed(t *testing.T) {
	ctx := WithDecisionMedia(context.Background(), map[string]DecisionMedia{"vision": {Images: []string{"a"}}})
	attached := attachDecisionMedia(ctx, "vision", Request{State: "s"})
	if attached.mediaKey() != (Request{Images: []string{"a"}}).mediaKey() {
		t.Fatal("a shared identity differs from the attachments' own")
	}
	changed := attached
	changed.Images = []string{"b"}
	if changed.mediaKey() == attached.mediaKey() || decideKey(changed) == decideKey(attached) {
		t.Fatal("new attachments kept the old identity")
	}
	if (Request{Images: []string{"a"}}).mediaKey() == (Request{Videos: []string{"a"}}).mediaKey() {
		t.Fatal("an image and a video share an identity")
	}
}

// net/http sends a request again when a kept connection turns out closed;
// a body in parts must be readable a second time, and carry its length.
func TestAMediaBodyCanBeSentAgain(t *testing.T) {
	long := "data:image/png;base64," + strings.Repeat("AAAA", 4000)
	body, err := (&Client{}).encodeMediaRequest(&api.DecisionRequest{State: "s", Images: &[]string{long}})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		if r.ContentLength != int64(len(data)) || !bytes.Contains(data, []byte(long)) {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		if r.URL.Path != "/again" {
			http.Redirect(w, r, "/again", http.StatusTemporaryRedirect)
		}
	}))
	defer server.Close()
	request, err := http.NewRequest(http.MethodPost, server.URL, body.reader())
	if err != nil {
		t.Fatal(err)
	}
	if err = body.describe(context.Background(), request); err != nil {
		t.Fatal(err)
	}
	response, err := server.Client().Do(request)
	if err != nil {
		t.Fatal(err)
	}
	_ = response.Body.Close()
	if response.StatusCode != http.StatusOK || response.Request.URL.Path != "/again" {
		t.Fatalf("status %d at %s", response.StatusCode, response.Request.URL.Path)
	}
}
