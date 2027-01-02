package extproc

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestFlatErrorWithoutTypeThroughGateway(t *testing.T) {
	tests := []struct {
		name, body, errorType, message, code string
		status                               int
	}{
		{"rate limit", `{"object":"error","message":"slow down","code":"request_quota"}`, "rate_limit_error", "slow down", "request_quota", http.StatusTooManyRequests},
		{"overloaded", `{"object":"error","message":"model overloaded","code":"temporarily_unavailable"}`, "server_error", "model overloaded", "temporarily_unavailable", http.StatusServiceUnavailable},
		{"typed control", `{"error":{"message":"slow down","type":"rate_limit_error","code":"burst_limit"}}`, "rate_limit_error", "slow down", "burst_limit", http.StatusTooManyRequests},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			h := newServedModelHarness(t)
			h.backend.answer = func(w http.ResponseWriter, _ *http.Request, _ map[string]any) bool {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(test.status)
				_, _ = w.Write([]byte(test.body))
				return true
			}
			base := h.serve(t)
			response, err := http.Post(base+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"vllm-sr/auto","messages":[{"role":"user","content":"hello"}]}`))
			require.NoError(t, err)
			defer func() { _ = response.Body.Close() }()
			body, err := io.ReadAll(response.Body)
			require.NoError(t, err)
			require.Equal(t, test.status, response.StatusCode, string(body))
			var envelope struct {
				Error struct {
					Type    string `json:"type"`
					Message string `json:"message"`
					Code    string `json:"code"`
				} `json:"error"`
			}
			require.NoError(t, json.Unmarshal(body, &envelope), string(body))
			require.Equal(t, test.errorType, envelope.Error.Type, string(body))
			require.Equal(t, test.message, envelope.Error.Message, string(body))
			require.Equal(t, test.code, envelope.Error.Code, string(body))
			require.Len(t, h.backend.takeCalls(), 1)
		})
	}
}
