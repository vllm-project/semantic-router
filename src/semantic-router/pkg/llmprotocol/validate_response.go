package llmprotocol

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"strings"
)

func ValidateResponse(response Response, limits Limits) error {
	if err := validateResponseEnvelope(response, limits); err != nil {
		return err
	}
	if response.Error != nil {
		return validateErrorResponse(response, limits)
	}
	if err := validateSuccessfulResponseEnvelope(response, limits); err != nil {
		return err
	}
	blocks := 0
	outputItems := 0
	itemIDs := make(map[string]struct{})
	for index, sequence := range append([][]OutputItem{response.Output}, response.Alternatives...) {
		// The stop reason is the primary output's, and a limit cuts only the
		// content it ends on.
		truncatable := index == 0 && StopsAtOutputLimit(response.StopReason)
		if err := validateOutputSequence(sequence, limits, truncatable, &outputItems, &blocks, itemIDs); err != nil {
			return err
		}
	}
	if limits.ContentBlocks > 0 && blocks > limits.ContentBlocks {
		return NewError(ErrorUpstreamUnavailable, "content_limit", "upstream content block limit exceeded", nil)
	}
	if err := ValidateUsage(response.Usage); err != nil {
		return err
	}
	return nil
}

func validateResponseEnvelope(response Response, limits Limits) error {
	if response.Generation == 0 {
		return NewError(ErrorInternal, "generation_required", "semantic generation is required", nil)
	}
	if exceeds(response.ID, limits.IdentifierBytes) || exceeds(response.ProviderRequestID, limits.IdentifierBytes) ||
		exceeds(response.Model, limits.ModelBytes) || exceeds(response.SourceStopReason, limits.IdentifierBytes) ||
		exceeds(response.MatchedStopSequence, limits.StopBytes) {
		return NewError(ErrorUpstreamUnavailable, "response_field_limit", "upstream response identity or model exceeds the configured limit", nil)
	}
	for _, sourceStop := range response.AlternativeSourceStopReasons {
		if exceeds(sourceStop, limits.IdentifierBytes) {
			return NewError(ErrorUpstreamUnavailable, "response_field_limit", "upstream response identity or model exceeds the configured limit", nil)
		}
	}
	return nil
}

func validateErrorResponse(response Response, limits Limits) error {
	if len(response.Output) > 0 || len(response.Alternatives) > 0 || response.StopReason != StopError || response.MatchedStopSequence != "" {
		return NewError(ErrorUpstreamUnavailable, "invalid_error_response", "an error response cannot contain output", nil)
	}
	if err := validateProtocolError(response.Error); err != nil {
		return err
	}
	if exceeds(response.Error.Code, limits.IdentifierBytes) || exceeds(response.Error.Parameter, limits.IdentifierBytes) ||
		exceeds(response.Error.Message, limits.TextBytes) {
		return NewError(ErrorUpstreamUnavailable, "response_error_limit", "upstream response error exceeds the configured limit", nil)
	}
	// Failed requests commonly have no token evidence at all. Keep the zero
	// value distinct from an explicit "unknown" usage report, while still
	// validating every provider-supplied count when usage is present.
	if response.Usage.State == "" {
		return nil
	}
	return ValidateUsage(response.Usage)
}

func validateSuccessfulResponseEnvelope(response Response, limits Limits) error {
	if strings.TrimSpace(response.ID) == "" {
		return NewError(ErrorUpstreamUnavailable, "response_id_required", "upstream response ID is required", nil)
	}
	if err := validateResponseStopReason(response); err != nil {
		return err
	}
	return validateResponseOutputCardinality(response, limits)
}

func validateResponseStopReason(response Response) error {
	if !validStopReason(response.StopReason) {
		return NewError(ErrorUpstreamUnavailable, "invalid_stop_reason", "upstream stop reason is invalid", nil)
	}
	if response.StopReason == StopSequence && response.MatchedStopSequence == "" {
		return NewError(ErrorUpstreamUnavailable, "matched_stop_sequence_required", "upstream stop_sequence reason requires the matched sequence", nil)
	}
	if response.StopReason != StopSequence && response.MatchedStopSequence != "" {
		return NewError(ErrorUpstreamUnavailable, "matched_stop_sequence_reason", "upstream matched stop sequence requires stop_sequence reason", nil)
	}
	return nil
}

func validateResponseOutputCardinality(response Response, limits Limits) error {
	if len(response.Output) == 0 && !StopAllowsEmptyOutput(response.StopReason) {
		return NewError(ErrorUpstreamUnavailable, "empty_response_output", "successful upstream response has no primary output", nil)
	}
	if limits.Alternatives > 0 && len(response.Alternatives) > limits.Alternatives {
		return NewError(ErrorUpstreamUnavailable, "alternatives_limit", "upstream response alternative limit exceeded", nil)
	}
	for _, alternative := range response.Alternatives {
		if len(alternative) == 0 {
			return NewError(ErrorUpstreamUnavailable, "empty_response_alternative", "upstream response contains an empty alternative", nil)
		}
	}
	return nil
}

// StopAllowsEmptyOutput reports a stop that explains a reply with no output: a
// model that ended its turn with nothing to say, which Anthropic documents for
// end_turn, a content filter, or an output limit spent before any output, such
// as on reasoning the client asked to omit.
func StopAllowsEmptyOutput(reason StopReason) bool {
	return reason == StopEndTurn || reason == StopContentFilter || StopsAtOutputLimit(reason)
}

// StopsAtOutputLimit reports a stop at the output token limit or the end of the
// context window, either of which can cut a reply in the middle of a call.
func StopsAtOutputLimit(reason StopReason) bool {
	return reason == StopMaxTokens || reason == StopContextWindow
}

// ToolCallStopAtOutputLimit reports a tool-call stop that the output token
// limit made: the reply's output tokens reached limit, the output limit of the
// request it answers, 0 for none. A backend can report a call that limit cut
// as a tool-call stop, as vLLM's buffered Chat reply does whenever its tool
// parser found a call, with the cut arguments closed or empty. Usage counts the
// tokens of every choice, so only a reply with one choice can be judged by it.
func ToolCallStopAtOutputLimit(reason StopReason, usage Usage, limit int64) bool {
	return reason == StopToolCall && limit > 0 && usage.State == UsageAvailable &&
		usage.OutputTotal.Value != nil && *usage.OutputTotal.Value >= limit
}

// TruncatedToolCall returns the function call an output limit cut short in the
// response, the last content of its output: its arguments are the start of a
// JSON object rather than a whole one. It returns nil for any other response.
func TruncatedToolCall(response Response, maximumDepth int) *ToolCall {
	if !StopsAtOutputLimit(response.StopReason) || len(response.Output) == 0 {
		return nil
	}
	contents := response.Output[len(response.Output)-1].Content
	if len(contents) == 0 {
		return nil
	}
	call := contents[len(contents)-1].ToolCall
	if call == nil || call.Kind != "" || ValidateJSONObject([]byte(call.Arguments), maximumDepth) == nil ||
		!truncatedArguments(call.Arguments, maximumDepth) {
		return nil
	}
	return call
}

func validateOutputSequence(
	sequence []OutputItem,
	limits Limits,
	truncatable bool,
	outputItems *int,
	blocks *int,
	itemIDs map[string]struct{},
) error {
	*outputItems += len(sequence)
	if limits.OutputItems > 0 && *outputItems > limits.OutputItems {
		return NewError(ErrorUpstreamUnavailable, "output_items_limit", "upstream output item limit exceeded", nil)
	}
	for index, item := range sequence {
		last := truncatable && index == len(sequence)-1
		if err := validateOutputItem(item, index, limits, last, blocks, itemIDs); err != nil {
			return err
		}
	}
	return nil
}

func validateOutputItem(
	item OutputItem,
	index int,
	limits Limits,
	truncatable bool,
	blocks *int,
	itemIDs map[string]struct{},
) error {
	if strings.TrimSpace(item.ID) == "" {
		return NewError(ErrorUpstreamUnavailable, "output_id_required", "upstream output item ID is required", nil)
	}
	if exceeds(item.ID, limits.IdentifierBytes) {
		return NewError(ErrorUpstreamUnavailable, "output_id_limit", "upstream output item ID exceeds the configured limit", nil)
	}
	if _, duplicate := itemIDs[item.ID]; duplicate {
		return NewError(ErrorUpstreamUnavailable, "duplicate_output_id", "upstream output item IDs must be unique", nil)
	}
	itemIDs[item.ID] = struct{}{}
	if item.Role != "" && item.Role != RoleAssistant && item.Role != RoleTool {
		return NewError(ErrorUpstreamUnavailable, "invalid_output_role", "upstream output role is invalid", nil)
	}
	if len(item.Content) == 0 {
		return NewError(ErrorUpstreamUnavailable, "empty_output_item", fmt.Sprintf("upstream output item %d is empty", index), nil)
	}
	for contentIndex, content := range item.Content {
		last := truncatable && contentIndex == len(item.Content)-1
		if err := validateOutputContent(item.Role, content, blocks, limits, last); err != nil {
			return err
		}
	}
	return nil
}

func validateOutputContent(role Role, content Content, blocks *int, limits Limits, truncatable bool) error {
	if role == RoleAssistant && content.Kind == ContentToolResult ||
		role == RoleTool && content.Kind != ContentToolResult {
		return NewError(ErrorUpstreamUnavailable, "invalid_output_role_content", "upstream output role and content do not match", nil)
	}
	(*blocks)++
	if err := validateContentBlock(content, blocks, limits, 0, truncatable); err != nil {
		return err
	}
	if content.Kind == ContentGeneratedImage && content.GeneratedImage.Status != ImageGenerationCompleted &&
		content.GeneratedImage.Status != ImageGenerationFailed {
		return NewError(
			ErrorUpstreamUnavailable,
			"nonterminal_image_generation_output",
			"upstream buffered image generation output is not terminal",
			nil,
		)
	}
	if content.Kind == ContentGeneratedAudio && (role != RoleAssistant || content.GeneratedAudio.ExpiresAt == nil) {
		return NewError(ErrorUpstreamUnavailable, "incomplete_generated_audio_output", "upstream generated audio output must be a complete assistant artifact", nil)
	}
	return nil
}

// ValidateTransportError enforces the bounded neutral contract before and
// after transport-error mutation. The public sanitizer may impose tighter
// limits before terminal evidence is persisted.
func ValidateTransportError(transportError TransportError, limits Limits) error {
	if transportError.Error == nil {
		return NewError(ErrorUpstreamUnavailable, "transport_error_required", "upstream transport error is missing", nil)
	}
	if err := validateProtocolError(transportError.Error); err != nil {
		return err
	}
	if exceeds(transportError.ProviderRequestID, limits.IdentifierBytes) ||
		exceeds(transportError.Error.Code, limits.IdentifierBytes) ||
		exceeds(transportError.Error.Parameter, limits.IdentifierBytes) ||
		exceeds(transportError.Error.Message, limits.TextBytes) {
		return NewError(ErrorUpstreamUnavailable, "transport_error_limit", "upstream transport error exceeds the configured limit", nil)
	}
	return nil
}

func validateProtocolError(protocolError *ProtocolError) error {
	if protocolError == nil {
		return NewError(ErrorUpstreamUnavailable, "protocol_error_required", "protocol error is missing", nil)
	}
	if !validErrorCategory(protocolError.Category) {
		return NewError(ErrorUpstreamUnavailable, "invalid_error_category", "protocol error category is invalid", nil)
	}
	if strings.TrimSpace(protocolError.Message) == "" {
		return NewError(ErrorUpstreamUnavailable, "error_message_required", "protocol error message is required", nil)
	}
	return nil
}

func validErrorCategory(category ErrorCategory) bool {
	switch category {
	case ErrorInvalidRequest, ErrorAuthentication, ErrorPermission, ErrorNotFound,
		ErrorConflict, ErrorUnsupportedFeature, ErrorRateLimited,
		ErrorUpstreamUnavailable, ErrorUpstreamTimeout, ErrorInternal:
		return true
	default:
		return false
	}
}

func ValidateUsage(usage Usage) error {
	if usage.State != UsageAvailable && usage.State != UsageUnavailable {
		return NewError(ErrorUpstreamUnavailable, "usage_state", "usage state is required", nil)
	}
	counts := []TokenCount{
		usage.InputUncached, usage.InputCacheRead, usage.InputCacheWrite,
		usage.InputCacheWrite5m, usage.InputCacheWrite1h,
		usage.OutputReasoning, usage.OutputOther, usage.InputTotal, usage.OutputTotal, usage.Total,
	}
	hasValue := false
	for _, count := range counts {
		if err := validateTokenCount(count); err != nil {
			return err
		}
		hasValue = hasValue || count.Value != nil
	}
	if usage.State == UsageUnavailable && hasValue {
		return NewError(ErrorUpstreamUnavailable, "usage_state", "unknown usage cannot carry token counts", nil)
	}
	if usage.State == UsageAvailable && !hasValue {
		return NewError(ErrorUpstreamUnavailable, "usage_state", "available usage requires at least one token count", nil)
	}
	return validateUsageTotals(usage)
}

func validateTokenCount(count TokenCount) error {
	if count.Value != nil && *count.Value < 0 {
		return NewError(ErrorUpstreamUnavailable, "negative_usage", "upstream usage cannot be negative", nil)
	}
	if count.Value == nil && count.Provenance != "" && count.Provenance != UsageUnknown {
		return NewError(ErrorUpstreamUnavailable, "usage_provenance", "usage provenance requires a value", nil)
	}
	if count.Value != nil && count.Provenance == "" {
		return NewError(ErrorUpstreamUnavailable, "usage_provenance", "usage value requires provenance", nil)
	}
	if !validUsageProvenance(count.Provenance) {
		return NewError(ErrorUpstreamUnavailable, "usage_provenance", "usage provenance is invalid", nil)
	}
	return nil
}

func validUsageProvenance(provenance UsageProvenance) bool {
	return provenance == "" || provenance == UsageAuthoritative || provenance == UsageDerived ||
		provenance == UsageEstimated || provenance == UsageUnknown
}

// validateUsageTotals refuses input and cache accounting that does not add up,
// and any total that overflows. An output or overall total that disagrees with
// its parts never fails the reply: a provider may count its reasoning outside
// its output, and ReconcileUsageTotals derives such totals from their parts.
func validateUsageTotals(usage Usage) error {
	checks := []struct {
		status  [2]bool
		refused bool
	}{
		{usageSumStatus(usage.InputTotal, usage.InputUncached, usage.InputCacheRead, usage.InputCacheWrite), true},
		{usageSumStatus(usage.InputCacheWrite, usage.InputCacheWrite5m, usage.InputCacheWrite1h), true},
		{usageSumStatus(usage.OutputTotal, usage.OutputReasoning, usage.OutputOther), false},
		{usageSumStatus(usage.Total, usage.InputTotal, usage.OutputTotal), false},
	}
	for _, check := range checks {
		if check.status[1] {
			return NewError(ErrorUpstreamUnavailable, "usage_overflow", "upstream usage totals overflow", nil)
		}
		if !check.status[0] && check.refused {
			return NewError(ErrorUpstreamUnavailable, "usage_total_mismatch", "upstream usage totals are inconsistent", nil)
		}
	}
	return nil
}

func usageSumStatus(total TokenCount, parts ...TokenCount) [2]bool {
	matches, overflow := countEqualsSum(total, parts...)
	return [2]bool{matches, overflow}
}

func countEqualsSum(total TokenCount, parts ...TokenCount) (bool, bool) {
	var sum int64
	complete := true
	for _, part := range parts {
		if part.Value == nil {
			complete = false
			continue
		}
		if *part.Value > math.MaxInt64-sum {
			return false, true
		}
		sum += *part.Value
	}
	if total.Value == nil {
		return true, false
	}
	// Optional usage buckets may be unknown. Known parts are a lower bound,
	// while a complete breakdown must add up exactly to its declared total.
	if complete {
		return sum == *total.Value, false
	}
	return sum <= *total.Value, false
}

func exceeds(value string, limit int) bool { return limit > 0 && len(value) > limit }

func validStopReason(reason StopReason) bool {
	switch reason {
	case "", StopEndTurn, StopMaxTokens, StopSequence, StopToolCall, StopContentFilter,
		StopPaused, StopContextWindow, StopCanceled, StopError, StopUnknown:
		return true
	default:
		return false
	}
}

func RequireCapabilities(format WireFormat, available, required CapabilitySet) error {
	if available.Contains(required) {
		return nil
	}
	missing := make([]string, 0)
	for _, name := range required.Names() {
		capability, err := ParseCapabilities([]string{name})
		if err != nil {
			return NewError(ErrorInternal, "capability_registry_invalid", "capability registry is invalid", err)
		}
		if !available.Contains(capability) {
			missing = append(missing, name)
		}
	}
	return NewError(
		ErrorUnsupportedFeature, "unsupported_capability",
		fmt.Sprintf("the %s API does not support: %s", format.APIName(), strings.Join(missing, ", ")), nil,
	)
}

func StableID(parts ...string) string {
	hash := sha256.New()
	var length [8]byte
	for _, part := range parts {
		binary.BigEndian.PutUint64(length[:], uint64(len(part)))
		_, _ = hash.Write(length[:])
		_, _ = hash.Write([]byte(part))
	}
	return "item_" + hex.EncodeToString(hash.Sum(nil)[:12])
}
