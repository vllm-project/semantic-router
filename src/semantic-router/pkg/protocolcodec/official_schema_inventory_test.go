package protocolcodec

import (
	"reflect"
	"sort"
	"testing"
)

// These inventories are the top-level request fields published by the
// OpenAI OpenAPI contract at 690521b1753dce0c6d6b275f583d22537679cff9 and the
// generated Anthropic Messages API types at
// d19dea9ed85bbb5fdb2d6f20fb6f903920ed23fa, plus the later published
// context-editing, thinking-token-count, iteration-usage, speed-mode, and
// message-thread fields.
// Every field is either represented semantically, decoded into an explicit
// unsupported_feature error, or refused with a dedicated documented request
// error; adding a silent JSON sink is not allowed.
func TestOfficialRequestFieldInventoriesAreClosed(t *testing.T) {
	tests := []struct {
		name       string
		wire       any
		official   []string
		extensions []string
	}{
		{
			name: "OpenAI Chat Completions",
			wire: chatRequestWire{},
			official: fields(
				"audio", "frequency_penalty", "function_call", "functions", "logit_bias", "logprobs",
				"max_completion_tokens", "max_tokens", "messages", "metadata", "modalities", "model",
				"moderation", "n", "parallel_tool_calls", "prediction", "presence_penalty",
				"prompt_cache_key", "prompt_cache_options", "prompt_cache_retention", "reasoning_effort",
				"response_format", "safety_identifier", "seed", "service_tier", "stop", "store", "stream",
				"stream_options", "temperature", "tool_choice", "tools", "top_logprobs", "top_p", "user",
				"verbosity", "web_search_options",
			),
			extensions: fields("chat_template_kwargs", "reasoning_budget_tokens", "reasoning_display", "top_k", "min_p", "repetition_penalty", "cache_salt"),
		},
		{
			name: "OpenAI Responses",
			wire: responsesRequestWire{},
			official: fields(
				"background", "context_management", "conversation", "include", "input", "instructions",
				"max_output_tokens", "max_tool_calls", "metadata", "model", "moderation", "parallel_tool_calls",
				"previous_response_id", "prompt", "prompt_cache_key", "prompt_cache_options",
				"prompt_cache_retention", "reasoning", "safety_identifier", "service_tier", "store", "stream",
				"stream_options", "temperature", "text", "tool_choice", "tools", "top_logprobs", "top_p",
				"truncation", "user",
			),
			extensions: fields("auto_store", "client_metadata"),
		},
		{
			name: "Anthropic Messages",
			wire: anthropicRequestWire{},
			official: fields(
				"cache_control", "container", "context_management", "inference_geo", "max_tokens", "messages", "metadata", "model",
				"output_config", "service_tier", "stop_sequences", "stream", "system", "temperature", "thinking",
				"thread", "tool_choice", "tools", "top_k", "top_p",
			),
			// Claude Code's auto mode sends it for Anthropic's classifier review.
			extensions: fields("safeguards"),
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			want := append(append([]string(nil), test.official...), test.extensions...)
			sort.Strings(want)
			if got := jsonFieldNames(reflect.TypeOf(test.wire)); !reflect.DeepEqual(got, want) {
				t.Fatalf("wire field inventory drifted\n got: %v\nwant: %v", got, want)
			}
		})
	}
}

func TestOfficialRequestFieldDispositionsAreClosed(t *testing.T) {
	tests := []struct {
		name        string
		wire        any
		semantic    []string
		transport   []string
		unsupported []string
		rejected    []string
		extensions  []string
		dropped     []string
	}{
		{
			name: "OpenAI Chat Completions",
			wire: chatRequestWire{},
			semantic: fields(
				"frequency_penalty", "logit_bias", "max_completion_tokens", "max_tokens", "messages", "metadata", "model",
				"n", "parallel_tool_calls", "presence_penalty", "prompt_cache_key", "prompt_cache_retention",
				"reasoning_effort", "response_format", "seed", "stop", "store", "stream", "temperature",
				"tool_choice", "tools", "top_p", "user",
			),
			unsupported: fields(
				"audio", "function_call", "functions", "logprobs", "modalities", "moderation",
				"prediction", "prompt_cache_options",
				"safety_identifier", "service_tier", "top_logprobs", "verbosity", "web_search_options",
			),
			extensions: fields("chat_template_kwargs", "reasoning_budget_tokens", "reasoning_display", "top_k", "min_p", "repetition_penalty", "cache_salt"),
			transport:  fields("stream_options"),
		},
		{
			name: "OpenAI Responses",
			wire: responsesRequestWire{},
			semantic: fields(
				"conversation", "include", "input", "instructions", "max_output_tokens", "metadata", "model",
				"parallel_tool_calls", "previous_response_id", "prompt_cache_key", "prompt_cache_retention",
				"reasoning", "store", "stream", "temperature", "text", "tool_choice", "tools", "top_p",
				"truncation", "user",
			),
			unsupported: fields(
				"background", "context_management", "max_tool_calls", "moderation", "prompt",
				"prompt_cache_options", "safety_identifier",
				"service_tier", "top_logprobs",
			),
			transport:  fields("stream_options"),
			extensions: fields("auto_store"),
			// Accepted but never forwarded; decode reports each as a dropped diagnostic.
			dropped: fields("client_metadata"),
		},
		{
			name: "Anthropic Messages",
			wire: anthropicRequestWire{},
			semantic: fields(
				"context_management", "max_tokens", "messages", "metadata", "model", "output_config", "stop_sequences", "stream",
				"system", "temperature", "thinking", "tool_choice", "tools", "top_k", "top_p",
			),
			unsupported: fields("cache_control", "container", "inference_geo", "service_tier"),
			// Anthropic's SDKs act on the thread-specific error code, so the
			// field fails with a dedicated invalid_request code, not unsupported_<field>.
			rejected:   fields("thread"),
			extensions: fields("safeguards"),
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			assertClosedFieldDisposition(t, test.name, jsonFieldNames(reflect.TypeOf(test.wire)), map[string][]string{
				"semantic": test.semantic, "transport": test.transport,
				"unsupported": test.unsupported, "rejected": test.rejected,
				"extension": test.extensions, "dropped": test.dropped,
			})
		})
	}
}

func TestOfficialResponseFieldInventoriesAreClosed(t *testing.T) {
	tests := []struct {
		name       string
		wire       any
		official   []string
		extensions []string
	}{
		{
			name: "OpenAI Chat Completions",
			wire: chatResponseWire{},
			official: fields(
				"choices", "created", "id", "metadata", "model", "moderation", "object", "service_tier", "system_fingerprint", "usage",
			),
			extensions: fields(
				"citations", "do_remote_decode", "do_remote_prefill", "ec_transfer_params", "error", "kv_transfer_params", "metrics",
				"prompt_logprobs", "prompt_routed_experts", "prompt_text", "prompt_token_ids", "remote_block_ids", "remote_engine_id",

				"provider", "remote_host", "remote_port", "search_results", "stats", "time_info", "usage_breakdown", "x_groq",
			),
		},
		{
			name: "OpenAI Responses",
			wire: responsesResponseWire{},
			official: fields(
				"access_programs", "background", "completed_at", "conversation", "created_at", "error", "id",
				"image", "incomplete_details", "instructions", "max_output_tokens", "max_tool_calls", "metadata",
				"model", "moderation", "object", "output", "output_text", "parallel_tool_calls", "previous_response_id",
				"prompt", "prompt_cache_key", "prompt_cache_options", "prompt_cache_retention", "reasoning",
				"safety_identifier", "service_tier", "status", "temperature", "text", "tool_choice",
				"tools", "top_logprobs", "top_p", "truncation", "usage", "user",
			),
			extensions: fields("billing", "conversation_id", "ec_transfer_params", "frequency_penalty", "input_messages", "kv_transfer_params", "output_messages", "presence_penalty", "store", "tool_usage"),
		},
		{
			name: "Anthropic Messages",
			wire: anthropicResponseWire{},
			official: fields(
				"container", "content", "context_management", "diagnostics", "id", "model", "role", "stop_details", "stop_reason",
				"stop_sequence", "type", "usage",
			),
			extensions: fields("error"),
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			want := append(append([]string(nil), test.official...), test.extensions...)
			sort.Strings(want)
			if got := jsonFieldNames(reflect.TypeOf(test.wire)); !reflect.DeepEqual(got, want) {
				t.Fatalf("wire field inventory drifted\n got: %v\nwant: %v", got, want)
			}
		})
	}
}

func TestOfficialUsageFieldInventoriesAreClosed(t *testing.T) {
	tests := []struct {
		name       string
		wire       any
		official   []string
		extensions []string
	}{
		{
			name: "OpenAI Chat Completions",
			wire: chatUsageWire{},
			official: fields(
				"completion_tokens", "completion_tokens_details", "compute_units", "prompt_tokens",
				"prompt_tokens_details", "total_tokens",
			),
			// xAI, Groq and OpenRouter accounting fields on their Chat endpoints,
			// DeepSeek prompt cache token extensions, and the charge a gateway
			// that bills per call reports.
			extensions: fields(
				"completion_time", "cost", "cost_details", "cost_in_usd_ticks", "is_byok", "num_sources_used",
				"prompt_cache_hit_tokens", "prompt_cache_miss_tokens",
				"prompt_time", "queue_time", "server_tool_use", "service_tier", "total_cost", "total_time",
			),
		},
		{
			name: "OpenAI Responses",
			wire: responsesUsageWire{},
			official: fields(
				"compute_units", "input_tokens", "input_tokens_details", "output_tokens",
				"output_tokens_details", "total_tokens",
			),
			extensions: fields("total_cost"),
		},
		{
			name: "Anthropic Messages",
			wire: anthropicUsageWire{},
			official: fields(
				"cache_creation", "cache_creation_input_tokens", "cache_read_input_tokens", "inference_geo",
				"input_tokens", "iterations", "output_tokens", "output_tokens_details", "server_tool_use", "service_tier",
				"speed",
			),
			extensions: fields("total_cost"),
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			want := append(append([]string(nil), test.official...), test.extensions...)
			sort.Strings(want)
			if got := jsonFieldNames(reflect.TypeOf(test.wire)); !reflect.DeepEqual(got, want) {
				t.Fatalf("usage field inventory drifted\n got: %v\nwant: %v", got, want)
			}
		})
	}
}
