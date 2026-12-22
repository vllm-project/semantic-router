package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

func TestResponseWarningsEmitsSingleSignalFailedOnRuntimeErrors(t *testing.T) {
	for _, reason := range []string{
		"systemone_timeout",
		"systemone_deadline_exceeded",
		"systemone_invalid_model_output",
		"systemone_unavailable",
		"systemone_overloaded",
		"systemone_breaker_open",
		"systemone_rejected",
		"systemone_failed",
	} {
		ctx := &RequestContext{
			VSRSignalErrors: map[string]string{
				"systemone:eval_intent": reason,
			},
		}
		require.Equal(t, headers.WarningSignalFailed, responseWarnings(ctx), "reason=%q", reason)
	}

	multi := &RequestContext{
		VSRSignalErrors: map[string]string{
			"complexity:eval_complexity": "systemone_timeout",
			"systemone:eval_intent":      "systemone_breaker_open",
		},
	}
	require.Equal(t, headers.WarningSignalFailed, responseWarnings(multi))
}

func TestResponseWarningsIgnoresNonRuntimeSignalErrors(t *testing.T) {
	ctx := &RequestContext{
		VSRSignalErrors: map[string]string{
			"image:resolution":     "image_features_unavailable",
			"systemone:tool_guard": "systemone_unreadable_tool_result",
			"systemone:long":       "systemone_max_length_exceeded",
			"systemone:partial":    "systemone_partial_scan",
			"projection:score":     "projection_input_failed",
		},
	}

	require.Empty(t, responseWarnings(ctx))
}

func TestResponseWarningsOmitsSignalFailedWhenNoSignalErrors(t *testing.T) {
	require.Empty(t, responseWarnings(&RequestContext{}))
	require.False(t, hasRuntimeSignalFailure(nil))
}

func TestWarningCodesIncludesSignalFailed(t *testing.T) {
	codes := headers.WarningCodes()
	found := false
	for _, c := range codes {
		if c.Code == headers.WarningSignalFailed {
			found = true
			require.NotEmpty(t, c.Doc)
			break
		}
	}
	require.True(t, found, "WarningCodes() must include %q", headers.WarningSignalFailed)
}
