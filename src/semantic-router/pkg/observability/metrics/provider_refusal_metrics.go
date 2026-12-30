package metrics

import (
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/consts"
)

// ProviderRefusals counts the answers a provider refused, by the model that
// refused and what the Router did with each.
var ProviderRefusals = promauto.NewCounterVec(prometheus.CounterOpts{
	Name: "llm_provider_refusals_total",
	Help: "Answers a provider refused (Anthropic stop_reason refusal, an OpenAI content_filter stop or a refusal in place of the answer), by the refusing model and outcome: retried (another vendor's model answered), retry_failed, no_other_vendor, passed (the client got the refusal) or next_turn (the instruction's next turn goes to another vendor).",
}, []string{"model", "outcome"})

// RecordProviderRefusal counts one refused answer.
func RecordProviderRefusal(model, outcome string) {
	if model == "" {
		model = consts.UnknownLabel
	}
	ProviderRefusals.WithLabelValues(model, outcome).Inc()
}

// ThinkingLeftOut counts the requests that a provider refused for thinking
// that is bound to another conversation, or for encrypted reasoning that it can't
// read, and that the Router sent again without it.
var ThinkingLeftOut = promauto.NewCounterVec(prometheus.CounterOpts{
	Name: "llm_thinking_left_out_total",
	Help: "Requests sent again without the thinking their provider refused as bound to another conversation or encrypted elsewhere, by model and by what changed (system, tools, messages, provider or unknown).",
}, []string{"model", "changed"})

// RecordThinkingLeftOut counts one such request.
func RecordThinkingLeftOut(model, changed string) {
	if model == "" {
		model = consts.UnknownLabel
	}
	ThinkingLeftOut.WithLabelValues(model, changed).Inc()
}
