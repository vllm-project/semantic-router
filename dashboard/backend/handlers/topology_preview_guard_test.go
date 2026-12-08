package handlers

import (
	"net/http"
	"net/http/httptest"
	"strconv"
	"testing"
	"time"

	dashboardauth "github.com/vllm-project/semantic-router/dashboard/backend/auth"
)

type fixedNetworks struct {
	network string
	ok      bool
}

func (n fixedNetworks) ClientNetwork(*http.Request) (string, bool) { return n.network, n.ok }

func previewAs(handler http.HandlerFunc, user string) int {
	request := httptest.NewRequest(http.MethodPost, "/api/topology/test-query", nil)
	request = request.WithContext(dashboardauth.WithAuthContext(request.Context(), dashboardauth.AuthContext{UserID: user}))
	recorder := httptest.NewRecorder()
	handler(recorder, request)
	return recorder.Code
}

// Many accounts of one network share its budget; a network that cannot be told
// apart from others is not counted; budgets come back after the window.
func TestRoutingPreviewGuardCountsPerNetwork(t *testing.T) {
	ok := func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) }
	now := time.Unix(1_800_000_000, 0)
	clock := func() time.Time { return now }

	shared := guardRoutingPreview(fixedNetworks{network: "n1", ok: true}, clock, ok)
	allowed := 0
	for user := 0; user < routingPreviewsPerNetwork+20; user++ {
		if previewAs(shared, "user-"+strconv.Itoa(user)) == http.StatusOK {
			allowed++
		}
	}
	if allowed != routingPreviewsPerNetwork {
		t.Fatalf("one network got %d previews from many accounts, want %d", allowed, routingPreviewsPerNetwork)
	}
	now = now.Add(routingPreviewWindow)
	if code := previewAs(shared, "user-0"); code != http.StatusOK {
		t.Fatalf("after the window a preview answered %d", code)
	}

	unknown := guardRoutingPreview(fixedNetworks{}, clock, ok)
	for user := 0; user < routingPreviewsPerNetwork+20; user++ {
		if code := previewAs(unknown, "user-"+strconv.Itoa(user)); code != http.StatusOK {
			t.Fatalf("an uncounted network refused account %d with %d", user, code)
		}
	}
}
