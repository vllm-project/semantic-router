package handlers

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
)

const (
	syntheticDecisionCredential = "synthetic-delegated-credential"
	syntheticDecisionRequest    = `{"state":"synthetic state","questions":{"task":{"type":"choice","instructions":"Which?","criteria":{"yes":"Yes","no":"No"}}}}`
)

func writeCatalogDecisionConfig(t *testing.T, endpoint, credentialMode string) string {
	t.Helper()
	authBlock := ""
	if credentialMode != "" {
		authBlock = "        auth:\n          credential: " + credentialMode + "\n"
	}
	config := "version: v0.5\nglobal:\n  model_catalog:\n    deployments:\n      remote-decider:\n" +
		"        provider: systemone\n        endpoint: " + endpoint + "\n        model: synthetic-decider\n        timeout_ms: 2000\n" +
		authBlock + "        capabilities:\n          question_types: [choice, score]\n"
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(config), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// emptyRuntime is a Router whose runtime publishes no deployment, as one whose
// decision model is an external API.
func emptyRuntime(t *testing.T, received *atomic.Value) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			body, _ := io.ReadAll(r.Body)
			if received != nil {
				received.Store(string(body))
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"deployments":[]}`))
	}))
	t.Cleanup(server.Close)
	return server
}

func asDecisionAdmin(request *http.Request, admin bool) *http.Request {
	perms := map[string]bool{auth.PermEvalRun: true, auth.PermConfigRead: true}
	if admin {
		perms[auth.PermConfigSecretsRead] = true
	}
	return request.WithContext(auth.WithAuthContext(request.Context(), auth.AuthContext{UserID: "synthetic-admin", Perms: perms}))
}

func decodeCapabilities(t *testing.T, response *httptest.ResponseRecorder) decisionModelCapabilities {
	t.Helper()
	var capabilities decisionModelCapabilities
	if err := json.Unmarshal(response.Body.Bytes(), &capabilities); err != nil {
		t.Fatalf("capabilities %d: %s", response.Code, response.Body.String())
	}
	return capabilities
}

// The Playground lists an external decision API the config's model catalog
// declares, with its endpoint and credential mode, while the Router's runtime
// lists nothing, and while the runtime's discovery fails.
func TestThePlaygroundListsAnExternalDecisionAPI(t *testing.T) {
	catalogSystemOnes = &catalogSystemOne{}
	configPath := writeCatalogDecisionConfig(t, "https://decisions.example.test/v1/systemone?tenant=synthetic", "delegated")
	failing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusBadGateway) }))
	t.Cleanup(failing.Close)

	for _, upstream := range []string{emptyRuntime(t, nil).URL, failing.URL} {
		response := httptest.NewRecorder()
		DecisionModelHandlerWithConfig(upstream, configPath, DecisionForward{})(response, httptest.NewRequest(http.MethodGet, "/api/decision-model/capabilities", nil))
		capabilities := decodeCapabilities(t, response)
		if response.Code != http.StatusOK || len(capabilities.Deployments) != 1 {
			t.Fatalf("capabilities %d: %+v", response.Code, capabilities)
		}
		deployment := capabilities.Deployments[0]
		if deployment.ID != "remote-decider" || !deployment.External || !deployment.Ready || deployment.Auth != decisionAuthDelegated ||
			deployment.Endpoint != "https://decisions.example.test/v1/systemone" || strings.Join(deployment.QuestionTypes, ",") != "choice,score" {
			t.Errorf("deployment %+v", deployment)
		}
	}
}

// An admin's test of an external decision API goes from the Dashboard to the
// API with the credential given for that test, and reports its latency; the
// credential reaches neither the Router nor the response.
func TestAnAdminTestsAnExternalDecisionAPIWithADelegatedCredential(t *testing.T) {
	catalogSystemOnes = &catalogSystemOne{}
	var authorization, received atomic.Value
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		authorization.Store(r.Header.Get("Authorization"))
		body, _ := io.ReadAll(r.Body)
		received.Store(string(body))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"synthetic-decider","answers":{"task":{"label":"yes"}}}`))
	}))
	t.Cleanup(api.Close)
	var routerBody atomic.Value
	runtime := emptyRuntime(t, &routerBody)
	handler := DecisionModelHandlerWithConfig(runtime.URL, writeCatalogDecisionConfig(t, api.URL+"/v1/systemone", "delegated"), DecisionForward{})
	post := func(body string, admin bool) *httptest.ResponseRecorder {
		response := httptest.NewRecorder()
		handler(response, asDecisionAdmin(httptest.NewRequest(http.MethodPost, "/api/decision-model/test", strings.NewReader(body)), admin))
		return response
	}
	request := `{"deployment":"remote-decider","request":` + syntheticDecisionRequest + `,"credential":"` + syntheticDecisionCredential + `"}`

	response := post(request, true)
	if response.Code != http.StatusOK || !strings.Contains(response.Body.String(), `"label":"yes"`) {
		t.Fatalf("test %d: %s", response.Code, response.Body.String())
	}
	if got, _ := authorization.Load().(string); got != "Bearer "+syntheticDecisionCredential {
		t.Errorf("the API received authorization %q", got)
	}
	if got, _ := received.Load().(string); !strings.Contains(got, "synthetic state") || strings.Contains(got, syntheticDecisionCredential) {
		t.Errorf("the API received %s", got)
	}
	if timing := response.Header().Get("Server-Timing"); !strings.HasPrefix(timing, "external;dur=") {
		t.Errorf("Server-Timing %q", timing)
	}
	if got, _ := routerBody.Load().(string); got != "" {
		t.Errorf("the Router received a test of an external API: %s", got)
	}
	if strings.Contains(response.Body.String(), syntheticDecisionCredential) {
		t.Error("the response repeats the credential")
	}

	if response := post(request, false); response.Code != http.StatusForbidden {
		t.Errorf("a non-admin test answered %d: %s", response.Code, response.Body.String())
	}
	without := `{"deployment":"remote-decider","request":` + syntheticDecisionRequest + `}`
	if response := post(without, true); response.Code != http.StatusBadRequest || !strings.Contains(response.Body.String(), "credential_required") {
		t.Errorf("a delegated test without a credential answered %d: %s", response.Code, response.Body.String())
	}
}

// An external decision API this host cannot reach is reported as such, by
// its host, without the API's error text or the credential.
func TestAnUnreachableExternalDecisionAPIIsNamed(t *testing.T) {
	catalogSystemOnes = &catalogSystemOne{}
	unreachable := closedHTTPAddress(t)
	handler := DecisionModelHandlerWithConfig(emptyRuntime(t, nil).URL, writeCatalogDecisionConfig(t, unreachable+"/v1/systemone", ""), DecisionForward{})
	response := httptest.NewRecorder()
	handler(response, asDecisionAdmin(httptest.NewRequest(http.MethodPost, "/api/decision-model/test",
		strings.NewReader(`{"deployment":"remote-decider","request":`+syntheticDecisionRequest+`,"credential":"`+syntheticDecisionCredential+`"}`)), true))
	host := strings.TrimPrefix(unreachable, "http://")
	if response.Code != http.StatusBadGateway || !strings.Contains(response.Body.String(), "external_unreachable") || !strings.Contains(response.Body.String(), host) {
		t.Fatalf("unreachable test %d: %s", response.Code, response.Body.String())
	}
	if strings.Contains(response.Body.String(), syntheticDecisionCredential) {
		t.Error("the error repeats the credential")
	}
}

// A test of a deployment the Router's runtime serves still goes to the
// Router, without any credential field its strict decoder would refuse.
func TestARuntimeDeploymentTestSendsTheRouterNoCredential(t *testing.T) {
	catalogSystemOnes = &catalogSystemOne{}
	var received atomic.Value
	runtime := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Method == http.MethodPost {
			body, _ := io.ReadAll(r.Body)
			received.Store(string(body))
			_, _ = w.Write([]byte(`{"answers":[]}`))
			return
		}
		_, _ = w.Write([]byte(`{"deployments":[{"id":"local","model":"local","ready":true,"question_types":["choice"],"surfaces":["decisions"]}]}`))
	}))
	t.Cleanup(runtime.Close)
	response := httptest.NewRecorder()
	DecisionModelHandlerWithConfig(runtime.URL, "", DecisionForward{})(response, asDecisionAdmin(httptest.NewRequest(http.MethodPost, "/api/decision-model/test",
		strings.NewReader(`{"deployment":"local","request":{"questions":[]},"credential":"`+syntheticDecisionCredential+`"}`)), true))
	if response.Code != http.StatusOK {
		t.Fatalf("runtime test %d: %s", response.Code, response.Body.String())
	}
	if got, _ := received.Load().(string); got != `{"deployment":"local","request":{"questions":[]}}` {
		t.Errorf("the Router received %s", got)
	}
}

// Through a local decision forward, a test goes to the forward at the
// deployment's path and query, with the forward's token in its header and
// the caller's credential in the deployment's own; the deployment is listed
// as forwarded.
func TestALocalForwardCarriesAnExternalDecisionTest(t *testing.T) {
	catalogSystemOnes = &catalogSystemOne{}
	var path, token, authorization atomic.Value
	forward := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path.Store(r.URL.RequestURI())
		token.Store(r.Header.Get(defaultDecisionForwardHeaderName))
		authorization.Store(r.Header.Get("Authorization"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"synthetic-decider","answers":{"task":{"label":"yes"}}}`))
	}))
	t.Cleanup(forward.Close)
	tokenFile := filepath.Join(t.TempDir(), "forward-token")
	if err := os.WriteFile(tokenFile, []byte("synthetic-forward-token\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	configPath := writeCatalogDecisionConfig(t, "https://decisions.example.test/v1/systemone?tenant=synthetic", "delegated")
	handler := DecisionModelHandlerWithConfig(emptyRuntime(t, nil).URL, configPath, DecisionForward{URL: forward.URL, TokenFile: tokenFile})

	listed := httptest.NewRecorder()
	handler(listed, httptest.NewRequest(http.MethodGet, "/api/decision-model/capabilities", nil))
	if capabilities := decodeCapabilities(t, listed); len(capabilities.Deployments) != 1 || !capabilities.Deployments[0].Forwarded {
		t.Fatalf("capabilities %+v", capabilities)
	}
	response := httptest.NewRecorder()
	handler(response, asDecisionAdmin(httptest.NewRequest(http.MethodPost, "/api/decision-model/test",
		strings.NewReader(`{"deployment":"remote-decider","request":`+syntheticDecisionRequest+`,"credential":"`+syntheticDecisionCredential+`"}`)), true))
	if response.Code != http.StatusOK {
		t.Fatalf("forwarded test %d: %s", response.Code, response.Body.String())
	}
	if got, _ := path.Load().(string); got != "/v1/systemone?tenant=synthetic" {
		t.Errorf("the forward received %q", got)
	}
	if got, _ := token.Load().(string); got != "synthetic-forward-token" {
		t.Errorf("the forward received token %q", got)
	}
	if got, _ := authorization.Load().(string); got != "Bearer "+syntheticDecisionCredential {
		t.Errorf("the forward received authorization %q", got)
	}

	t.Setenv("SYNTHETIC_FORWARD_TOKEN", "synthetic-env-token")
	fromEnv := httptest.NewRecorder()
	DecisionModelHandlerWithConfig(emptyRuntime(t, nil).URL, configPath, DecisionForward{URL: forward.URL, TokenEnv: "SYNTHETIC_FORWARD_TOKEN"})(fromEnv,
		asDecisionAdmin(httptest.NewRequest(http.MethodPost, "/api/decision-model/test",
			strings.NewReader(`{"deployment":"remote-decider","request":`+syntheticDecisionRequest+`,"credential":"`+syntheticDecisionCredential+`"}`)), true))
	if got, _ := token.Load().(string); fromEnv.Code != http.StatusOK || got != "synthetic-env-token" {
		t.Errorf("a token from the environment: %d, the forward received %q", fromEnv.Code, got)
	}

	if err := os.Remove(tokenFile); err != nil {
		t.Fatal(err)
	}
	missing := httptest.NewRecorder()
	handler(missing, asDecisionAdmin(httptest.NewRequest(http.MethodPost, "/api/decision-model/test",
		strings.NewReader(`{"deployment":"remote-decider","request":`+syntheticDecisionRequest+`,"credential":"`+syntheticDecisionCredential+`"}`)), true))
	if missing.Code != http.StatusServiceUnavailable || !strings.Contains(missing.Body.String(), "forward_unavailable") || strings.Contains(missing.Body.String(), syntheticDecisionCredential) {
		t.Errorf("a forward without its token answered %d: %s", missing.Code, missing.Body.String())
	}
}

// An external API refusing the test's credential never answers 401, which the
// Dashboard's client takes as its own session ending; a request that is not
// an object is refused before it is forwarded.
func TestAnExternalDecisionAPIRefusingTheCredentialKeepsTheSession(t *testing.T) {
	catalogSystemOnes = &catalogSystemOne{}
	api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = w.Write([]byte(`{"error":"invalid_api_key"}`))
	}))
	t.Cleanup(api.Close)
	handler := DecisionModelHandlerWithConfig(emptyRuntime(t, nil).URL, writeCatalogDecisionConfig(t, api.URL+"/v1/systemone", "delegated"), DecisionForward{})
	post := func(body string) *httptest.ResponseRecorder {
		response := httptest.NewRecorder()
		handler(response, asDecisionAdmin(httptest.NewRequest(http.MethodPost, "/api/decision-model/test", strings.NewReader(body)), true))
		return response
	}
	response := post(`{"deployment":"remote-decider","request":` + syntheticDecisionRequest + `,"credential":"` + syntheticDecisionCredential + `"}`)
	if response.Code == http.StatusUnauthorized || response.Code < 400 {
		t.Fatalf("a refused credential answered %d: %s", response.Code, response.Body.String())
	}
	// A native-schema deployment takes the request as a JSON object as it is.
	nativeConfig := writeCatalogDecisionConfig(t, api.URL+"/v1/systemone", "delegated")
	raw, _ := os.ReadFile(nativeConfig)
	native := strings.Replace(string(raw), "        model: synthetic-decider\n", "        model: synthetic-decider\n        schema: vllm-sr/4.0\n", 1)
	if err := os.WriteFile(nativeConfig, []byte(native), 0o600); err != nil {
		t.Fatal(err)
	}
	catalogSystemOnes = &catalogSystemOne{}
	handler = DecisionModelHandlerWithConfig(emptyRuntime(t, nil).URL, nativeConfig, DecisionForward{})
	for _, request := range []string{"null", `"text"`, "[]"} {
		response := post(`{"deployment":"remote-decider","request":` + request + `,"credential":"` + syntheticDecisionCredential + `"}`)
		if response.Code != http.StatusBadRequest || !strings.Contains(response.Body.String(), "invalid_request") {
			t.Errorf("request %s answered %d: %s", request, response.Code, response.Body.String())
		}
	}
}
