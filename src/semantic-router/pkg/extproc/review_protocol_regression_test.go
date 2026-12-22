package extproc

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// A response-policy body warning renders the client response a second time.
// That render must not report the same translation loss a second time.
func TestReviewBufferedPolicyBodyRewriteReportsCacheWarningOnce(t *testing.T) {
	router := &OpenAIRouter{}
	ctx := &RequestContext{
		SourceFormat:        llmprotocol.AnthropicMessagesV1,
		TargetFormat:        llmprotocol.OpenAIChatV1,
		RequestModel:        "public-model",
		TraceContext:        t.Context(),
		VSRSelectedDecision: responseGuardDecision(groundedGuard(config.ResponseGuardAnnotate, true, "")),
	}
	const reason = "Messages requires numeric cache buckets; the unreported bucket is zero-filled for representation, while settlement retains unknown usage"
	counter := metrics.TranslationLossyTotal.WithLabelValues("anthropic", "openai", "dropped", reason)
	before := testutil.ToFloat64(counter)
	body := []byte(`{"id":"response_1","model":"source-model","choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"prompt_tokens_details":{"cached_tokens":1}}}`)

	response := router.handleNonStreamingResponseBody(body, ctx, 0, false)
	common := response.GetResponseBody().GetResponse()
	if common == nil {
		t.Fatalf("buffered response failed: %+v", response)
	}
	if got := string(common.GetBodyMutation().GetBody()); !strings.Contains(got, "[Unverified Response]") {
		t.Fatalf("response-policy body rewrite did not run: %q", got)
	}
	warning := protocolDiagnosticsHeader(common.GetHeaderMutation())
	if got := strings.Count(warning, `field="usage.cache`); got != 1 {
		t.Fatalf("usage.cache appears %d times after body rewrite: %q", got, warning)
	}
	if got := testutil.ToFloat64(counter) - before; got != 1 {
		t.Fatalf("usage.cache metric increased by %v, want 1", got)
	}
}

func TestReviewDecoratedTransportErrorReportsLateDiagnostic(t *testing.T) {
	router := &OpenAIRouter{}
	ctx := &RequestContext{
		SourceFormat:       llmprotocol.AnthropicMessagesV1,
		TargetFormat:       llmprotocol.OpenAIChatV1,
		UpstreamStatusCode: 429,
		RequestID:          "request_1",
		RequestModel:       "public-model",
	}
	const reason = "upstream field is not part of the wire contract; a same-format reply forwards it unchanged"
	counter := metrics.TranslationLossyTotal.WithLabelValues("anthropic", "openai", "dropped", reason)
	before := testutil.ToFloat64(counter)
	body := []byte(`{"error":{"type":"invalid_request_error","code":"content_filter","message":"blocked","param":null,"innererror":{"content_filter_result":{"hate":{"filtered":true}}}}}`)

	response := router.handleUpstreamTransportError(body, ctx)
	common := response.GetResponseBody().GetResponse()
	if common == nil || common.GetBodyMutation() == nil {
		t.Fatalf("transport error was not translated: %+v", response)
	}
	warning := protocolDiagnosticsHeader(common.GetHeaderMutation())
	if got := strings.Count(warning, `field="error.innererror"`); got != 1 {
		t.Fatalf("error.innererror appears %d times in warning header: %q", got, warning)
	}
	if got := testutil.ToFloat64(counter) - before; got != 1 {
		t.Fatalf("transport diagnostic metric increased by %v, want 1", got)
	}
}

func TestReviewWarningHeaderEncodesControlBytes(t *testing.T) {
	diagnostics := llmprotocol.Diagnostics{{
		Action: llmprotocol.DiagnosticDropped,
		Reason: "vendor extension",
		Field:  "vendor\x00\x1f\x7f;%",
	}}
	value, included := formatWarnings(nil, nil, diagnostics)
	if included != 1 {
		t.Fatalf("included %d diagnostics, want 1", included)
	}
	for _, escaped := range []string{"%00", "%1F", "%7F", "%25"} {
		if !strings.Contains(value, escaped) {
			t.Errorf("warning header does not encode %s: %q", escaped, value)
		}
	}
	for _, b := range []byte(value) {
		if b < 0x20 || b == 0x7f {
			t.Fatalf("warning header contains a control byte 0x%02x: %q", b, value)
		}
	}
}

func TestReviewBufferedDiagnosticTruncationCountsOnlyReportedEntries(t *testing.T) {
	const reason = "review bounded diagnostics count"
	ctx := &RequestContext{
		SourceFormat: llmprotocol.AnthropicMessagesV1,
		TargetFormat: llmprotocol.OpenAIChatV1,
	}
	for i := 0; i < 100; i++ {
		ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, llmprotocol.Diagnostic{
			Action: llmprotocol.DiagnosticDropped,
			Reason: reason,
			Field:  "vendor." + strings.Repeat("x", 80),
		})
	}
	counter := metrics.TranslationLossyTotal.WithLabelValues("anthropic", "openai", "dropped", reason)
	before := testutil.ToFloat64(counter)
	warning, ok := bufferedWarnings(ctx)
	if !ok {
		t.Fatal("buffered diagnostics were not reported")
	}
	formatted, included := formatWarnings(nil, nil, ctx.ProtocolDiagnostics)
	if included == 0 || included >= len(ctx.ProtocolDiagnostics) || warning != formatted ||
		!strings.Contains(warning, "truncated;count=") {
		t.Fatalf("warning was not bounded: included=%d warning=%q", included, warning)
	}
	if got := testutil.ToFloat64(counter) - before; got != float64(included) {
		t.Fatalf("truncated diagnostics metric increased by %v, want %d", got, included)
	}
}

// A refused protection release is listed after the translation diagnostics,
// so a header truncated at its limit drops it first and counts it in the
// truncated member; the metric counts only the translation diagnostics the
// header carries.
func TestReviewBufferedWarningsListReleaseRefusalLastAndTruncateItFirst(t *testing.T) {
	const reason = "review bounded diagnostics with a refused release"
	ctx := &RequestContext{
		SourceFormat: llmprotocol.AnthropicMessagesV1,
		TargetFormat: llmprotocol.OpenAIChatV1,
	}
	for i := 0; i < 100; i++ {
		ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, llmprotocol.Diagnostic{
			Action: llmprotocol.DiagnosticDropped,
			Reason: reason,
			Field:  "vendor." + strings.Repeat("x", 80),
		})
	}
	ctx.protectionReleaseWarnings = llmprotocol.Diagnostics{{
		Action: llmprotocol.DiagnosticDropped,
		Reason: protectionReleaseReasonInterval,
		Field:  "x-vsr-protection-release",
	}}
	counter := metrics.TranslationLossyTotal.WithLabelValues("anthropic", "openai", "dropped", reason)
	before := testutil.ToFloat64(counter)
	warning, ok := bufferedWarnings(ctx)
	if !ok {
		t.Fatal("buffered diagnostics were not reported")
	}
	_, included := formatWarnings(nil, nil, ctx.ProtocolDiagnostics)
	truncated := fmt.Sprintf("truncated;count=%d", len(ctx.ProtocolDiagnostics)+1-included)
	if included == 0 || included >= len(ctx.ProtocolDiagnostics) || !strings.HasSuffix(warning, truncated) ||
		strings.Contains(warning, "x-vsr-protection-release") {
		t.Fatalf("refusal not truncated first: included=%d warning=%q", included, warning)
	}
	if got := testutil.ToFloat64(counter) - before; got != float64(included) {
		t.Fatalf("truncated diagnostics metric increased by %v, want %d", got, included)
	}
}

// A refusal must not change which translation diagnostics fit. Nine of them,
// the last as long as still fits beside the reserved truncated;count=9, fill
// the header; a refusal that made the reserve count=10 pushed the ninth out
// of the header and out of the metric.
func TestReviewBufferedWarningsReleaseRefusalKeepsTranslationReserve(t *testing.T) {
	const reason = "review refusal keeps the translation reserve"
	diagnostic := func(field int) llmprotocol.Diagnostic {
		return llmprotocol.Diagnostic{Action: llmprotocol.DiagnosticDropped, Reason: reason, Field: "vendor." + strings.Repeat("x", field)}
	}
	var diagnostics llmprotocol.Diagnostics
	for i := 0; i < 8; i++ {
		diagnostics = append(diagnostics, diagnostic(380))
	}
	last := 1
	for {
		if _, included := formatWarnings(nil, nil, append(slices.Clone(diagnostics), diagnostic(last+1))); included < 9 {
			break
		}
		last++
	}
	diagnostics = append(diagnostics, diagnostic(last))
	refusal := llmprotocol.Diagnostic{Action: llmprotocol.DiagnosticDropped, Reason: protectionReleaseReasonInterval, Field: "x-vsr-protection-release"}
	counter := metrics.TranslationLossyTotal.WithLabelValues("anthropic", "openai", "dropped", reason)
	for _, refusals := range []llmprotocol.Diagnostics{nil, {refusal}} {
		ctx := &RequestContext{
			SourceFormat:              llmprotocol.AnthropicMessagesV1,
			TargetFormat:              llmprotocol.OpenAIChatV1,
			ProtocolDiagnostics:       slices.Clone(diagnostics),
			protectionReleaseWarnings: refusals,
		}
		before := testutil.ToFloat64(counter)
		warning, ok := bufferedWarnings(ctx)
		included := strings.Count(warning, `field="vendor.`)
		counted := testutil.ToFloat64(counter) - before
		if !ok || included != 9 || counted != 9 || len(warning) > warningsSizeLimit {
			t.Errorf("refusals=%d: included %d, counted %v, header %d bytes; want 9, 9, at most %d",
				len(refusals), included, counted, len(warning), warningsSizeLimit)
		}
	}
}
