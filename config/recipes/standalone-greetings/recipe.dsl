# =============================================================================
# SIGNALS
# =============================================================================

SIGNAL keyword standalone_greeting {
  operator: "OR"
  keywords: ["^[\\s\\v\\p{Z}\\x{0085}]*(hi|hello|hey|good[\\s\\p{Zs}]{1,3}(morning|afternoon|evening)|你好|您好|早上好|下午好|晚上好)[!！?？.。,，]{0,3}[\\s\\v\\p{Z}\\x{0085}]*$"]
  method: "regex"
}

SIGNAL context greeting_short_request {
  max_tokens: "16"
}

SIGNAL conversation greeting_one_user {
  feature: { source: { role: "user", type: "message" }, type: "count" }
  predicate: { gte: 1, lte: 1 }
}

SIGNAL conversation greeting_non_user {
  feature: { source: { role: "non_user", type: "message" }, type: "exists" }
}

SIGNAL conversation greeting_tools {
  feature: { source: { type: "tool_definition" }, type: "exists" }
}

SIGNAL conversation greeting_tool_required {
  feature: { source: { type: "tool_choice_required" }, type: "exists" }
}

SIGNAL conversation greeting_tool_calls {
  feature: { source: { type: "assistant_tool_call" }, type: "exists" }
}

SIGNAL conversation greeting_tool_results {
  feature: { source: { type: "assistant_tool_cycle" }, type: "exists" }
}

SIGNAL input_modality greeting_text {
  modality: "text"
}

SIGNAL input_modality greeting_image {
  modality: "image"
}

SIGNAL input_modality greeting_audio {
  modality: "audio"
}

SIGNAL input_modality greeting_video {
  modality: "video"
}

SIGNAL input_modality greeting_file {
  modality: "file"
}

# =============================================================================
# ROUTES
# =============================================================================

ROUTE standalone_greeting {
  PRIORITY 20
  WHEN keyword("standalone_greeting") AND context("greeting_short_request") AND conversation("greeting_one_user") AND input_modality("greeting_text") AND NOT (conversation("greeting_non_user") OR conversation("greeting_tools") OR conversation("greeting_tool_required") OR conversation("greeting_tool_calls") OR conversation("greeting_tool_results") OR input_modality("greeting_image") OR input_modality("greeting_audio") OR input_modality("greeting_video") OR input_modality("greeting_file"))
  MODEL "greeting-model" (reasoning = false),
        "general-model" (reasoning = false)
  ALGORITHM static
}

ROUTE general {
  PRIORITY 10
  MODEL "general-model" (reasoning = false)
  ALGORITHM static
}
