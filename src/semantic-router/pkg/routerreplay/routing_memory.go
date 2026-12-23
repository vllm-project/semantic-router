package routerreplay

// The routing-memory API's responses
// (GET /api/v1/observability/routing-memory/...): what the Router remembers of
// each agent session's routing and what the session policy decided, as labels
// and numbers. No field carries user or assistant text, nor a hash that points
// at it.

// RoutingMemoryStep is a (model, effort) step.
type RoutingMemoryStep struct {
	Model  string `json:"model"`
	Effort string `json:"effort,omitempty"`
}

// RoutingMemoryCostSplit is a session's spend and what two other policies
// would have spent on the same tokens.
type RoutingMemoryCostSplit struct {
	Actual     float64 `json:"actual"`
	AlwaysKeep float64 `json:"always_keep"`
	AlwaysBest float64 `json:"always_best"`
	CurrentMix float64 `json:"current_mix"`
}

// RoutingMemoryCacheSummary is a session's prompt cache use.
type RoutingMemoryCacheSummary struct {
	ReadTokens  int     `json:"read_tokens"`
	WriteTokens int     `json:"write_tokens"`
	SavingsUSD  float64 `json:"savings_usd"`
}

// RoutingMemorySessionSummary is one session of the list.
type RoutingMemorySessionSummary struct {
	SessionRef string `json:"session_ref"`
	Harness    string `json:"harness"`
	Recipe     string `json:"recipe"`
	FirstAt    string `json:"first_at"`
	LastAt     string `json:"last_at"`
	// Live is whether the session's last activity is within its memory's
	// time to live.
	Live        bool                      `json:"live"`
	Turns       int                       `json:"turns"`
	Requests    int                       `json:"requests"`
	Segments    int                       `json:"segments"`
	CostUSD     RoutingMemoryCostSplit    `json:"cost_usd"`
	Cache       RoutingMemoryCacheSummary `json:"cache"`
	Switches    int                       `json:"switches"`
	Escalations int                       `json:"escalations"`
	Flaps       int                       `json:"flaps"`
	Fallbacks   int                       `json:"fallbacks"`
	// Recorded are the turns the session policy recorded, which Fallbacks
	// count among; Unavailable are the fallbacks whose decision call failed.
	Recorded    int `json:"recorded_turns"`
	Unavailable int `json:"unavailable_fallbacks"`
	// ClientProtocol is the wire format the session's client called the
	// Router with: openai.chat.v1, openai.responses.v1 or
	// anthropic.messages.v1. Empty when its records don't say.
	ClientProtocol string `json:"client_protocol,omitempty"`
}

// RoutingMemorySessionList is a page of sessions.
type RoutingMemorySessionList struct {
	Sessions   []RoutingMemorySessionSummary `json:"sessions"`
	NextCursor *string                       `json:"next_cursor"`
	RoutingMemoryScanInfo
}

// RoutingMemoryScanInfo says which scan a list or fleet view comes from: when
// it finished and the start of the window it read (empty when it read every
// retained record). The mock carries neither.
type RoutingMemoryScanInfo struct {
	RefreshedAt string `json:"refreshed_at,omitempty"`
	Since       string `json:"since,omitempty"`
}

// RoutingMemorySegment is one task of a session.
type RoutingMemorySegment struct {
	ID                 int                 `json:"id"`
	Type               string              `json:"type"`
	Role0              string              `json:"role0"`
	OpenedTurn         int                 `json:"opened_turn"`
	LastTurn           int                 `json:"last_turn"`
	Status             string              `json:"status"`
	Turns              int                 `json:"turns"`
	ModelSteps         []RoutingMemoryStep `json:"model_steps"`
	ReturnsFrom        []int               `json:"returns_from"`
	OpenerResolvedLast bool                `json:"opener_resolved_last"`
}

// RoutingMemoryUtility is one action's utility terms, in USD.
type RoutingMemoryUtility struct {
	U          float64 `json:"u"`
	Quality    float64 `json:"quality"`
	Tokens     float64 `json:"tokens"`
	Cache      float64 `json:"cache"`
	Latency    float64 `json:"latency"`
	Friction   float64 `json:"friction"`
	Hysteresis float64 `json:"hysteresis"`
}

// RoutingMemoryDeterministic is what the conversation showed of the turn.
type RoutingMemoryDeterministic struct {
	ToolResults  int    `json:"tool_results"`
	ToolFailures int    `json:"tool_failures"`
	Test         string `json:"test"`
	Retry        bool   `json:"retry"`
	Interrupt    bool   `json:"interrupt"`
}

// RoutingMemoryTurnCache is the held model's prompt cache at the turn.
type RoutingMemoryTurnCache struct {
	PrefixTokens int     `json:"prefix_tokens"`
	LastWriteAt  string  `json:"last_write_at,omitempty"`
	TTLSeconds   int     `json:"ttl_s"`
	PWarm        float64 `json:"p_warm_at_turn"`
	// Curve is [seconds since the last write, warm probability], at most 8
	// points.
	Curve [][2]float64 `json:"curve"`
}

// RoutingMemoryTurnCost is a turn's spend by part.
type RoutingMemoryTurnCost struct {
	Uncached   float64 `json:"uncached"`
	CacheRead  float64 `json:"cache_read"`
	CacheWrite float64 `json:"cache_write"`
	Output     float64 `json:"output"`
	Total      float64 `json:"total"`
}

// RoutingMemoryCounterfactual is what another policy would have spent.
type RoutingMemoryCounterfactual struct {
	AlwaysKeep RoutingMemoryPricedStep `json:"always_keep"`
	AlwaysBest RoutingMemoryPricedStep `json:"always_best"`
}

// RoutingMemoryPricedStep is a step and its cost.
type RoutingMemoryPricedStep struct {
	Step RoutingMemoryStep `json:"step"`
	Cost float64           `json:"cost"`
}

// RoutingMemoryOutcome is how a turn's answer went, as the next turn showed.
type RoutingMemoryOutcome struct {
	Feedback     *string `json:"feedback"`
	ToolFailures int     `json:"tool_failures"`
	Test         string  `json:"test"`
	Retry        bool    `json:"retry"`
	Interrupt    bool    `json:"interrupt"`
	SessionEnd   bool    `json:"session_end"`
}

// RoutingMemoryTurn is one user instruction of a session.
type RoutingMemoryTurn struct {
	Turn           int                             `json:"turn"`
	At             string                          `json:"at"`
	GapSeconds     float64                         `json:"gap_s"`
	SegmentID      int                             `json:"segment_id"`
	Continuity     map[string]float64              `json:"continuity"`
	Feedback       map[string]float64              `json:"feedback"`
	Confidence     float64                         `json:"confidence"`
	Role           string                          `json:"role"`
	Type           string                          `json:"type"`
	Complexity     string                          `json:"complexity"`
	Pace           string                          `json:"pace"`
	Source         string                          `json:"source"`
	FallbackCause  string                          `json:"fallback_cause,omitempty"`
	Deterministic  RoutingMemoryDeterministic      `json:"deterministic"`
	Cache          RoutingMemoryTurnCache          `json:"cache"`
	Utilities      map[string]RoutingMemoryUtility `json:"utilities"`
	Chosen         string                          `json:"chosen"`
	Margin         float64                         `json:"margin"`
	HysteresisBand *[2]float64                     `json:"hysteresis_band"`
	RuleFired      *string                         `json:"rule_fired"`
	Step           RoutingMemoryStep               `json:"step"`
	Requests       int                             `json:"requests"`
	Cost           RoutingMemoryTurnCost           `json:"cost"`
	Counterfactual RoutingMemoryCounterfactual     `json:"counterfactual"`
	Outcome        *RoutingMemoryOutcome           `json:"outcome"`
	ReplayIDs      []string                        `json:"replay_ids"`
	// HeldRequests are the turn's tool requests protection held on the
	// decision of their instruction.
	HeldRequests int `json:"held_requests"`
	// Failover is what failed over in the turn, nil when nothing did.
	Failover *RoutingMemoryTurnFailover `json:"failover,omitempty"`
	// UnscoredReason is why the session policy scored no action for the
	// turn: first_instruction, no_held_step or no_decision as the policy
	// recorded it, or tool_turn, subagent, side_request or policy_off as the
	// turn's first record shows. Omitted on a scored turn, and where the
	// records don't say.
	UnscoredReason string `json:"unscored_reason,omitempty"`
}

// RoutingMemoryTurnFailover is what failed over in a turn: the session
// failover's move of its selection off a vendor it kept off; the requests a
// fallback answered, and the model that answered the last of them; whether
// the routed model was retried first; and the step the session returns to
// once the vendor cools down.
type RoutingMemoryTurnFailover struct {
	Moved            *RoutingMemoryFailoverMove `json:"moved,omitempty"`
	FallbackRequests int                        `json:"fallback_requests,omitempty"`
	ServedBy         string                     `json:"served_by,omitempty"`
	RetriedSameModel bool                       `json:"retried_same_model,omitempty"`
	Anchor           *RoutingMemoryStep         `json:"anchor,omitempty"`
}

// RoutingMemoryFailoverMove is a selection the session failover moved off a
// vendor, from one model to another.
type RoutingMemoryFailoverMove struct {
	Vendor string `json:"vendor"`
	From   string `json:"from"`
	To     string `json:"to"`
}

// RoutingMemoryTransition counts the moves from one step to another.
type RoutingMemoryTransition struct {
	From  RoutingMemoryStep `json:"from"`
	To    RoutingMemoryStep `json:"to"`
	Count int               `json:"count"`
}

// RoutingMemorySessionView is one session: its summary, tasks, turns and the
// moves between its steps.
type RoutingMemorySessionView struct {
	Summary     RoutingMemorySessionSummary `json:"summary"`
	Segments    []RoutingMemorySegment      `json:"segments"`
	Turns       []RoutingMemoryTurn         `json:"turns"`
	Transitions []RoutingMemoryTransition   `json:"transitions"`
}

// RoutingMemoryFleetView aggregates the sessions of a window.
type RoutingMemoryFleetView struct {
	Stickiness       []RoutingMemoryStickiness  `json:"stickiness"`
	Switching        []RoutingMemorySwitching   `json:"switching"`
	Calibration      []RoutingMemoryCalibration `json:"calibration"`
	Regret           []RoutingMemoryRegret      `json:"regret"`
	FallbacksRate    float64                    `json:"fallbacks_rate"`
	MemoryErrorsRate float64                    `json:"memory_errors_rate"`
	// The rates are of the turns the session policy recorded: FallbacksRate
	// the share decided on the deterministic fallback, UnavailableRate the
	// share whose decision call failed. A turn it recorded nothing for, such
	// as one before the policy was on, counts in UnrecordedTurns only.
	RecordedTurns   int     `json:"recorded_turns"`
	UnrecordedTurns int     `json:"unrecorded_turns"`
	UnavailableRate float64 `json:"unavailable_rate"`
	RoutingMemoryScanInfo
}

// RoutingMemoryStickiness is the sessions of one length bin.
type RoutingMemoryStickiness struct {
	TurnsBin   string  `json:"turns_bin"`
	Sessions   int     `json:"sessions"`
	SavingsP50 float64 `json:"savings_usd_p50"`
	SavingsP90 float64 `json:"savings_usd_p90"`
}

// RoutingMemorySwitching is one group's switching rates per turn.
type RoutingMemorySwitching struct {
	Group           string  `json:"group"`
	SwitchRate      float64 `json:"switch_rate_per_turn"`
	FlapRate        float64 `json:"flap_rate_per_turn"`
	EscalationsRate float64 `json:"escalations_per_turn"`
}

// RoutingMemoryCalibration is one probability bin of an answer and how often
// the next turn showed a negative outcome.
type RoutingMemoryCalibration struct {
	Answer               string  `json:"answer"`
	BinLo                float64 `json:"bin_lo"`
	BinHi                float64 `json:"bin_hi"`
	N                    int     `json:"n"`
	ObservedNegativeRate float64 `json:"observed_negative_rate"`
}

// RoutingMemoryRegret is the turns of one regret bin, its lower bound in USD.
type RoutingMemoryRegret struct {
	BinUSD float64 `json:"bin_usd"`
	Turns  int     `json:"turns"`
}

// RoutingMemoryMock is the mock endpoint's deterministic sample.
type RoutingMemoryMock struct {
	Sessions RoutingMemorySessionList `json:"sessions"`
	Session  RoutingMemorySessionView `json:"session"`
	Fleet    RoutingMemoryFleetView   `json:"fleet"`
}
