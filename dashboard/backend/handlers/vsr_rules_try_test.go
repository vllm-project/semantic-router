package handlers

import (
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/systemone"
)

// Try it uses only the authenticated management transport.
func TestVSRRulesTryForwardsWithoutClientCredentials(t *testing.T) {
	const rules = `{"app":"guard","parts":[{"id":"try","text":"psql --host=prod-db.internal"}]}`
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		assert.Equal(t, systemone.ForwardPath, r.URL.Path)
		assert.Equal(t, "Bearer trusted-management", r.Header.Get("Authorization"))
		assert.Empty(t, r.Header.Get("Api-Key"))
		forwarded, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
			return
		}
		assert.JSONEq(t, `{"listener":"public","method":"POST","path":"/v1/systemone/rules","request":`+rules+`}`, string(forwarded))
		_, _ = io.WriteString(w, `{"revision":"r1","parts":[{"id":"try","coverage":"complete","matches":["prod_database"],"spans":[],"unchecked":[]}]}`)
	}))
	defer upstream.Close()
	data, err := os.ReadFile(createValidTestConfig(t, t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}
	// The fixture's listener binds rules on System One; a second listener binds none.
	ruled := strings.Replace(string(data), "    port: 8801\n",
		"    port: 8801\n    apis:\n      systemone:\n        vsr:\n          rules:\n            recipe: default\n            guard:\n              - {type: keyword, name: prod_database}\n"+
			"  - name: internal\n    address: 0.0.0.0\n    port: 8802\n    apis:\n      systemone: {}\n", 1)
	if ruled == string(data) {
		t.Fatal("fixture listener not found")
	}
	configPath := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(configPath, []byte(ruled), 0o600); err != nil {
		t.Fatal(err)
	}
	handler := VSRRulesTryHandler(configPath, upstream.URL, decisionModelCredentialProvider{token: "trusted-management"})

	body := `{"listener":"public","request":` + rules + `}`
	response := httptest.NewRecorder()
	request := httptest.NewRequest(http.MethodPost, "/api/vsr/rules/try", strings.NewReader(body))
	request.Header.Set("Authorization", "Bearer browser-session")
	request.Header.Set("Api-Key", "browser-api-key")
	handler(response, request)

	if response.Code != http.StatusOK || !strings.Contains(response.Body.String(), `"matches":["prod_database"]`) {
		t.Fatalf("try answered %d %s", response.Code, response.Body.String())
	}
	assert.NotContains(t, response.Body.String(), "trusted-management")

	for name, bad := range map[string]string{
		"unknown listener":               `{"listener":"nobody","request":{"app":"guard","parts":[]}}`,
		"a listener that binds no rules": `{"listener":"internal","request":{"app":"guard","parts":[]}}`,
		"no listener":                    `{"request":{"app":"guard","parts":[]}}`,
		"extra field":                    `{"listener":"public","request":{},"key":"x"}`,
	} {
		response := httptest.NewRecorder()
		handler(response, httptest.NewRequest(http.MethodPost, "/api/vsr/rules/try", strings.NewReader(bad)))
		if response.Code < 400 || response.Code >= 500 {
			t.Errorf("%s: %d %s", name, response.Code, response.Body.String())
		}
	}
}
