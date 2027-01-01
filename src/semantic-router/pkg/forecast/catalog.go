// Package forecast is the single prediction contract for routing.
// Predictors fill a Snapshot. Selection, protection, and session policy read
// it. Capacity limits stay outside this package: max_tokens answers whether a
// request can run, a forecast answers how much work it is likely to take.
package forecast

const (
	HorizonNextCall    = "next_call"
	HorizonInstruction = "instruction"
	HorizonTask        = "task"

	ScopeRequest  = "request"
	ScopeMain     = "main"
	ScopeSubagent = "subagent"

	SourceFact             = "fact"
	SourceConfigured       = "configured"
	SourceCandidateModel   = "candidate_estimate"
	SourceObserveEstimator = "observe_estimator"
	SourceSessionHistory   = "session_history"
	SourceCategoryPrior    = "category_prior"
	SourceDefault          = "default"
	SourceDerived          = "derived"
	SourceBackendProgram   = "backend_program"

	QuantityInputTokens      = "input_tokens"
	QuantityNextOutputTokens = "next_output_tokens"
	QuantityNextLLMMs        = "next_llm_ms"
	QuantityNextTool         = "next_tool"
	QuantityRemainingSteps   = "remaining_steps"
	QuantityRemainingTurns   = "remaining_turns"
	QuantityRemainingTokens  = "remaining_tokens"
	QuantityProgramForecast  = "program_forecast"

	ConsumerRouting    = "routing"
	ConsumerSelection  = "selection_cost"
	ConsumerProtection = "protection_cache_economics"
	ConsumerSession    = "session_policy"
	ConsumerAdmission  = "admission"
	ConsumerObserve    = "observe"
	ConsumerAnalysis   = "analysis"
)

// Spec is the catalog entry for one predicted quantity: what it is, how it is
// produced, whether live routing may use it, and which policy reads it.
type Spec struct {
	Name      string `json:"name"`
	Horizon   string `json:"horizon"`
	Predicts  string `json:"predicts"`
	Algorithm string `json:"algorithm"`
	Apply     string `json:"apply"`
	Use       string `json:"use"`
	Consumer  string `json:"consumer"`
}

// Catalog is the published prediction contract.
func Catalog() []Spec {
	return []Spec{
		{
			Name:      QuantityInputTokens,
			Horizon:   HorizonNextCall,
			Predicts:  "Tokens already present in this request.",
			Algorithm: "Request-visible token or script-aware byte count. This is a fact, not a forecast.",
			Apply:     "always",
			Use:       "Route by context length, compress, and admit against the model window.",
			Consumer:  ConsumerRouting,
		},
		{
			Name:      QuantityNextOutputTokens,
			Horizon:   HorizonNextCall,
			Predicts:  "Output tokens of the current model call.",
			Algorithm: "Use the decision-model output_length bands when candidate estimates are present. Otherwise use the configured expected_output_tokens cost forecast. The CLI HistGBM estimator stays observe-only.",
			Apply:     "when_configured_or_estimates_apply",
			Use:       "Price the current call for multi_factor cost and estimated-cost ceilings. Do not treat it as max_tokens.",
			Consumer:  ConsumerSelection,
		},
		{
			Name:      QuantityNextLLMMs,
			Horizon:   HorizonNextCall,
			Predicts:  "Latency of the current model call, and of the following tool when one is already known.",
			Algorithm: "CLI ObserveEstimator: harness/model medians, or HistGradientBoosting when at least 30 labeled rows exist.",
			Apply:     "never",
			Use:       "Record in Replay and CLI eval. Live routing does not wait on this estimate.",
			Consumer:  ConsumerObserve,
		},
		{
			Name:      QuantityNextTool,
			Horizon:   HorizonNextCall,
			Predicts:  "Whether the current call will emit a tool call, and which tool is most likely.",
			Algorithm: "Observe-only. p_tool is 1 when a tool row or had_tool_call is already known, else 0. A known tool row may time that tool. This is not a predicted probability.",
			Apply:     "never",
			Use:       "Record for later evaluation. Do not switch models from this quantity.",
			Consumer:  ConsumerObserve,
		},
		{
			Name:      QuantityRemainingSteps,
			Horizon:   HorizonInstruction,
			Predicts:  "How many model requests the current instruction is expected to take, including its tool loop.",
			Algorithm: "Mean of the session's last eight instruction request counts, drawn toward the default of 5 with weight 4.",
			Apply:     "when_session_policy_apply",
			Use:       "Session policy prices an instruction as remaining_steps times the step's token prices. Observe mode records the same number without changing the route.",
			Consumer:  ConsumerSession,
		},
		{
			Name:      QuantityRemainingTurns,
			Horizon:   HorizonTask,
			Predicts:  "How many user turns remain in the current task.",
			Algorithm: "Replay prior groups records by Decision and a 30-minute window, averages the record count, and stores avg-1. Live remaining is prior minus effective session turns. If no accepted prior exists, use default_remaining_turns (3). This prior currently counts Replay records, including tool-loop requests. User turns stay a separate quantity from tool steps.",
			Apply:     "always_for_cache_economics",
			Use:       "Protection cache economics multiplies per-turn savings by remaining_turns and compares that with the prefix rewrite cost.",
			Consumer:  ConsumerProtection,
		},
		{
			Name:      QuantityRemainingTokens,
			Horizon:   HorizonTask,
			Predicts:  "Output tokens still expected after this call, for the current instruction or task.",
			Algorithm: "remaining_steps times next_output_tokens when both are present.",
			Apply:     "never",
			Use:       "Record for budget analysis. Live spend limits keep using measured usage and configured reserves.",
			Consumer:  ConsumerObserve,
		},
		{
			Name:      QuantityProgramForecast,
			Horizon:   HorizonNextCall,
			Predicts:  "Backend forecasts for Programs that already exist.",
			Algorithm: "Read from the serving backend. These values describe running Programs, not the new request.",
			Apply:     "never",
			Use:       "Keep as analysis evidence. Do not rank a new request or set its token budget from them.",
			Consumer:  ConsumerAnalysis,
		},
	}
}

// SpecByName returns the catalog entry for name.
func SpecByName(name string) (Spec, bool) {
	for _, spec := range Catalog() {
		if spec.Name == name {
			return spec, true
		}
	}
	return Spec{}, false
}
