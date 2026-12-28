package contextcompression

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"
)

type testRecoveryStore struct {
	entries map[string]RecoveryEntry
	err     error
}

func (store *testRecoveryStore) Put(
	_ context.Context,
	entry RecoveryEntry,
	_ time.Duration,
) error {
	if store.err != nil {
		return store.err
	}
	if store.entries == nil {
		store.entries = make(map[string]RecoveryEntry)
	}
	store.entries[entry.Scope+":"+entry.Key] = entry
	return nil
}

func (store *testRecoveryStore) Get(
	_ context.Context,
	scope string,
	key string,
) (RecoveryEntry, error) {
	entry, ok := store.entries[scope+":"+key]
	if !ok {
		return RecoveryEntry{}, ErrRecoveryNotFound
	}
	return entry, nil
}

func (store *testRecoveryStore) Health(context.Context) error { return store.err }
func (store *testRecoveryStore) Close() error                 { return nil }
func (store *testRecoveryStore) InvalidateScope(
	_ context.Context,
	scope string,
) (int64, error) {
	var count int64
	for key, entry := range store.entries {
		if entry.Scope == scope {
			delete(store.entries, key)
			count++
		}
	}
	return count, store.err
}

func TestServiceUsesToolIntentAndRequestBudget(t *testing.T) {
	body := map[string]interface{}{
		"model": "model",
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "find authentication failures"},
			map[string]interface{}{
				"role": "assistant",
				"tool_calls": []interface{}{map[string]interface{}{
					"id": "call_1",
					"function": map[string]interface{}{
						"name":      "search_logs",
						"arguments": `{"service":"auth"}`,
					},
				}},
			},
			map[string]interface{}{
				"role":         "tool",
				"tool_call_id": "call_1",
				"content": strings.Repeat("irrelevant billing row\n", 300) +
					"auth validator failed\n" +
					strings.Repeat("irrelevant inventory row\n", 300),
			},
			map[string]interface{}{
				"role":         "tool",
				"tool_call_id": "call_2",
				"content":      strings.Repeat("unrelated trace\n", 500),
			},
		},
	}
	ir := ParseRequestIR(body, Provenance{})
	service := NewService()
	result := service.Apply(context.Background(), Request{
		Model:   "model",
		Request: ir,
		Policy: Policy{
			Mode: ModeAuto,
			Budget: Budget{
				TargetTokens: 500,
			},
			Targets: Targets{
				ToolOutputs: TargetPolicy{
					Mode:         TargetExtractive,
					MinTokens:    100,
					TargetTokens: 120,
				},
			},
		},
		TokenCounter: HeuristicTokenCounter{},
	})
	if !result.Applied || result.BlocksCompressed != 2 {
		t.Fatalf("Apply() = %#v, want two compressed blocks", result)
	}
	if !strings.Contains(result.Plan.Targets[0].Query+result.Plan.Targets[1].Query, "search_logs") {
		t.Fatalf("tool intent was not used: %#v", result.Plan.Targets)
	}
	if result.TokensAfter >= result.TokensBefore {
		t.Fatalf("tokens did not decrease: before=%d after=%d", result.TokensBefore, result.TokensAfter)
	}
	encoded, _ := json.Marshal(body)
	if !strings.Contains(string(encoded), "auth validator failed") {
		t.Fatalf("relevant tool evidence was not retained: %s", encoded)
	}
	if result.Plan.Quality == "" {
		t.Fatal("quality guard outcome was not recorded")
	}
}

func TestServiceAccumulatesEstimatedCostSavings(t *testing.T) {
	service := NewService()
	service.RecordEstimatedCostSavings(0.125)
	service.RecordEstimatedCostSavings(0.375)
	if got := service.Stats().EstimatedCostSavedUSD; got != 0.5 {
		t.Fatalf("EstimatedCostSavedUSD = %v, want 0.5", got)
	}
}

func TestServiceProtectsLiveHistory(t *testing.T) {
	oldUser := strings.Repeat("old project notes ", 300)
	body := map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "system", "content": "system policy"},
			map[string]interface{}{"role": "user", "content": oldUser},
			map[string]interface{}{"role": "assistant", "content": strings.Repeat("old answer ", 300)},
			map[string]interface{}{"role": "user", "content": "live question"},
			map[string]interface{}{"role": "assistant", "content": "latest assistant"},
		},
	}
	ir := ParseRequestIR(body, Provenance{})
	result := NewService().Apply(context.Background(), Request{
		Request: ir,
		Policy: Policy{
			Mode: ModeAlways,
			Targets: Targets{
				History: TargetPolicy{
					Mode:         TargetExtractive,
					MinTokens:    10,
					TargetTokens: 30,
				},
			},
		},
		TokenCounter: HeuristicTokenCounter{},
	})
	if !result.Applied {
		t.Fatal("history compression was not applied")
	}
	messages := body["messages"].([]interface{})
	if messages[0].(map[string]interface{})["content"] != "system policy" ||
		messages[3].(map[string]interface{})["content"] != "live question" ||
		messages[4].(map[string]interface{})["content"] != "latest assistant" {
		t.Fatal("protected history was modified")
	}
	if messages[1].(map[string]interface{})["content"] == oldUser {
		t.Fatal("old history was not compressed")
	}
}

func TestServiceProtectsTypedRAGByDefault(t *testing.T) {
	content := strings.Repeat("retrieved evidence ", 300)
	body := map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "question"},
			map[string]interface{}{
				"role":         "tool",
				"tool_call_id": "custom-rag-id",
				"content":      content,
			},
		},
	}
	ir := ParseRequestIR(body, Provenance{
		RAGToolCallIDs: map[string]struct{}{"custom-rag-id": {}},
	})
	result := NewService().Apply(context.Background(), Request{
		Request: ir,
		Policy: Policy{
			Mode: ModeAlways,
			Targets: Targets{
				ToolOutputs: TargetPolicy{Mode: TargetExtractive, MinTokens: 10, TargetTokens: 30},
				RAG:         TargetPolicy{Mode: TargetPreserve},
			},
		},
		TokenCounter: HeuristicTokenCounter{},
	})
	if result.Applied {
		t.Fatal("protected RAG content was compressed")
	}
}

// Memories the context plugin injects keep their own target policy: the
// tool result under its call is compressed as memory, not as a tool output.
func TestServiceCompressesInjectedMemoryByItsOwnPolicy(t *testing.T) {
	content := strings.Repeat("personal memory evidence ", 300)
	body := map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "system", "content": "system"},
			map[string]interface{}{"role": "user", "content": "earlier question"},
			map[string]interface{}{"role": "assistant", "tool_calls": []interface{}{map[string]interface{}{
				"id": "memory_1", "type": "function", "function": map[string]interface{}{"name": "vsr_memory_context", "arguments": "{}"},
			}}},
			map[string]interface{}{"role": "tool", "tool_call_id": "memory_1", "content": content},
			map[string]interface{}{"role": "assistant", "content": "earlier answer"},
			map[string]interface{}{"role": "user", "content": "live question"},
		},
	}
	apply := func(memory TargetMode) ServiceResult {
		ir := ParseRequestIR(body, Provenance{MemoryToolCallIDs: map[string]struct{}{"memory_1": {}}})
		return NewService().Apply(context.Background(), Request{
			Request: ir,
			Policy: Policy{
				Mode: ModeAlways,
				Targets: Targets{
					ToolOutputs: TargetPolicy{Mode: TargetExtractive, MinTokens: 10, TargetTokens: 30},
					Memory:      TargetPolicy{Mode: memory, MinTokens: 10, TargetTokens: 30},
				},
			},
			TokenCounter: HeuristicTokenCounter{},
		})
	}
	if result := apply(TargetPreserve); result.Applied {
		t.Fatal("preserved memory content was compressed as a tool output")
	}
	if result := apply(TargetExtractive); !result.Applied || result.Plan.Targets[0].Kind != TargetMemory {
		t.Fatalf("memory content compressed as %+v", result.Plan.Targets)
	}
}

func TestParseRequestIRProtectsAtomicLatestToolExchange(t *testing.T) {
	body := map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "question"},
			map[string]interface{}{
				"role": "assistant",
				"tool_calls": []interface{}{map[string]interface{}{
					"id":       "call-1",
					"function": map[string]interface{}{"name": "lookup", "arguments": "{}"},
				}},
			},
			map[string]interface{}{
				"role":         "tool",
				"tool_call_id": "call-1",
				"content":      "result",
			},
		},
	}
	ir := ParseRequestIR(body, Provenance{})
	if !ir.Messages[1].Protected || !ir.Messages[2].Protected {
		t.Fatalf("tool exchange was not protected atomically: %#v", ir.Messages)
	}
}

func TestServiceRecoverableCompressionStoresOriginal(t *testing.T) {
	original := strings.Repeat("large recoverable context ", 300)
	body := map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "question"},
			map[string]interface{}{"role": "tool", "tool_call_id": "call", "content": original},
		},
	}
	store := &testRecoveryStore{}
	result := NewService().Apply(context.Background(), Request{
		Scope:    "trusted-scope",
		Request:  ParseRequestIR(body, Provenance{}),
		Recovery: store,
		Policy: Policy{
			Mode: ModeAlways,
			Targets: Targets{
				ToolOutputs: TargetPolicy{
					Mode:         TargetRecoverable,
					MinTokens:    10,
					TargetTokens: 30,
				},
			},
			Recovery: RecoveryPolicy{
				Enabled:            true,
				TTL:                time.Minute,
				MaxBytesPerRequest: len(original) + 1,
			},
		},
		TokenCounter: HeuristicTokenCounter{},
	})
	if !result.Applied || len(result.RecoveryKeys) != 1 {
		t.Fatalf("recoverable Apply() = %#v", result)
	}
	key := result.RecoveryKeys[0]
	entry, err := store.Get(context.Background(), "trusted-scope", key)
	if err != nil || entry.Content != original {
		t.Fatalf("recovery entry = %#v, %v", entry, err)
	}
	encoded, _ := json.Marshal(body)
	if !strings.Contains(string(encoded), RetrieveToolName) {
		t.Fatal("recovery marker was not injected")
	}
}

func TestServiceEmptyScopeRecoverableDoesNotStore(t *testing.T) {
	original := strings.Repeat("large recoverable context ", 300)
	for _, tc := range []struct {
		name  string
		scope string
	}{
		{name: "empty", scope: ""},
		{name: "whitespace", scope: "   "},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := map[string]interface{}{
				"messages": []interface{}{
					map[string]interface{}{"role": "user", "content": "question"},
					map[string]interface{}{"role": "tool", "tool_call_id": "call", "content": original},
				},
			}
			store := &testRecoveryStore{}
			result := NewService().Apply(context.Background(), Request{
				Scope:    tc.scope,
				Request:  ParseRequestIR(body, Provenance{}),
				Recovery: store,
				Policy: Policy{
					Mode: ModeAlways,
					Targets: Targets{
						ToolOutputs: TargetPolicy{
							Mode:         TargetRecoverable,
							MinTokens:    10,
							TargetTokens: 30,
						},
					},
					Recovery: RecoveryPolicy{
						Enabled:            true,
						TTL:                time.Minute,
						MaxBytesPerRequest: len(original) + 1,
					},
					FailureMode: FailureClosed,
				},
				TokenCounter: HeuristicTokenCounter{},
			})
			if result.Failure != nil {
				t.Fatalf("empty-scope recoverable Apply() failed: %#v", result)
			}
			if len(result.RecoveryKeys) != 0 {
				t.Fatalf("empty-scope recoverable issued recovery keys: %#v", result)
			}
			if len(store.entries) != 0 {
				t.Fatalf("empty-scope recoverable wrote recovery store: %#v", store.entries)
			}
			encoded, _ := json.Marshal(body)
			if strings.Contains(string(encoded), RetrieveToolName) {
				t.Fatal("empty-scope recoverable injected recovery marker")
			}
			if !result.Applied {
				t.Fatal("empty-scope recoverable did not fall back to compression")
			}
			content := body["messages"].([]interface{})[1].(map[string]interface{})["content"].(string)
			if content == original {
				t.Fatal("empty-scope recoverable left original uncompressed")
			}
		})
	}
}

func TestServiceRecoverableCompressionPreservesJSON(t *testing.T) {
	original := `{"status":"failed","logs":"` +
		strings.Repeat("irrelevant logs ", 400) +
		`","code":500}`
	body := map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "find failed status"},
			map[string]interface{}{"role": "tool", "tool_call_id": "call", "content": original},
		},
	}
	result := NewService().Apply(context.Background(), Request{
		Scope:    "trusted-scope",
		Request:  ParseRequestIR(body, Provenance{}),
		Recovery: &testRecoveryStore{},
		Policy: Policy{
			Mode: ModeAlways,
			Targets: Targets{
				ToolOutputs: TargetPolicy{
					Mode:         TargetRecoverable,
					MinTokens:    10,
					TargetTokens: 40,
				},
			},
			Recovery: RecoveryPolicy{
				Enabled:            true,
				MaxBytesPerRequest: len(original) + 1,
			},
		},
		TokenCounter: HeuristicTokenCounter{},
	})
	if !result.Applied || len(result.RecoveryKeys) != 1 {
		t.Fatalf("recoverable JSON result = %#v", result)
	}
	content := body["messages"].([]interface{})[1].(map[string]interface{})["content"].(string)
	if !json.Valid([]byte(content)) {
		t.Fatalf("recoverable compression corrupted JSON: %s", content)
	}
}

func TestServiceDerivesBudgetFromSelectedModelCapabilities(t *testing.T) {
	body := map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "question"},
			map[string]interface{}{
				"role":    "tool",
				"content": strings.Repeat("large tool output ", 1000),
			},
		},
	}
	result := NewService().Apply(context.Background(), Request{
		Model:   "selected-model",
		Request: ParseRequestIR(body, Provenance{}),
		Policy: Policy{
			Mode: ModeAuto,
			Budget: Budget{
				TriggerAuto: true,
				TargetAuto:  true,
				ReserveAuto: true,
			},
			Targets: Targets{
				ToolOutputs: TargetPolicy{
					Mode:         TargetExtractive,
					MinTokens:    100,
					TargetTokens: 200,
				},
			},
		},
		Capabilities: ModelContextCapabilities{
			ContextWindow:   2048,
			RequestedOutput: 512,
		},
		TokenCounter: HeuristicTokenCounter{},
	})
	if result.Plan.AvailableInputTokens != 1536 ||
		result.Plan.ReservedOutputTokens != 512 ||
		result.Plan.TargetRequestTokens > 1536 {
		t.Fatalf("model-aware plan = %#v", result.Plan)
	}
	if !result.Applied {
		t.Fatal("model-aware budget did not trigger compression")
	}
}

func TestServiceReportsRecoveryBackendFailure(t *testing.T) {
	body := map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "question"},
			map[string]interface{}{
				"role":    "tool",
				"content": strings.Repeat("recoverable output ", 200),
			},
		},
	}
	result := NewService().Apply(context.Background(), Request{
		Scope:    "scope",
		Request:  ParseRequestIR(body, Provenance{}),
		Recovery: &testRecoveryStore{err: errors.New("backend unavailable")},
		Policy: Policy{
			Mode: ModeAlways,
			Targets: Targets{
				ToolOutputs: TargetPolicy{
					Mode:         TargetRecoverable,
					MinTokens:    10,
					TargetTokens: 20,
				},
			},
			Recovery: RecoveryPolicy{
				Enabled:            true,
				MaxBytesPerRequest: 1 << 20,
			},
			FailureMode: FailureClosed,
		},
		TokenCounter: HeuristicTokenCounter{},
	})
	if result.Failure == nil || result.Applied {
		t.Fatalf("backend failure result = %#v", result)
	}
}

func TestServiceRollsBackAppliedBlocksOnRecoveryFailure(t *testing.T) {
	firstContent := strings.Repeat("first recoverable output ", 200)
	secondContent := strings.Repeat("second output ", 200)
	body := map[string]interface{}{
		"messages": []interface{}{
			map[string]interface{}{"role": "user", "content": "question"},
			map[string]interface{}{
				"role":         "tool",
				"tool_call_id": "call_1",
				"content":      firstContent,
			},
			map[string]interface{}{
				"role":         "tool",
				"tool_call_id": "call_2",
				"content":      secondContent,
			},
		},
	}
	ir := ParseRequestIR(body, Provenance{})
	store := &testRecoveryStore{}
	result := NewService().Apply(context.Background(), Request{
		Scope:    "scope",
		Request:  ir,
		Recovery: store,
		Policy: Policy{
			Mode: ModeAlways,
			Targets: Targets{
				ToolOutputs: TargetPolicy{
					Mode:         TargetRecoverable,
					MinTokens:    10,
					TargetTokens: 20,
				},
			},
			Recovery: RecoveryPolicy{
				Enabled:            true,
				MaxBytesPerRequest: len(firstContent),
			},
		},
		TokenCounter: HeuristicTokenCounter{},
	})
	if result.Failure == nil {
		t.Fatalf("expected failure from recovery byte-limit, got %#v", result)
	}
	firstBlock := ir.Messages[1].Blocks[0]
	if firstBlock.Text != firstContent {
		t.Fatalf("first block not rolled back after recovery failure: got %q, want %q", firstBlock.Text[:80], firstContent[:80])
	}
	if len(store.entries) != 1 {
		t.Fatalf("store should retain the first committed entry, got %d", len(store.entries))
	}
}

func TestServiceKeepsCompressedToolOutputsStableAsHistoryGrows(t *testing.T) {
	targets := Targets{ToolOutputs: TargetPolicy{Mode: TargetExtractive, MinTokens: 100, TargetTokens: 120}}
	for _, tc := range []struct {
		name   string
		policy Policy
	}{
		{
			name: "auto budget past the context window",
			policy: Policy{
				Mode:    ModeAuto,
				Budget:  Budget{TriggerAuto: true, TargetAuto: true, ReserveAuto: true},
				Targets: targets,
			},
		},
		{
			name: "fixed request target",
			policy: Policy{
				Mode:    ModeAlways,
				Budget:  Budget{TargetTokens: 4000},
				Targets: targets,
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			messages := []interface{}{map[string]interface{}{"role": "user", "content": "find the failing auth check"}}
			compressed := map[string]string{}
			pressured := 0
			for call := 0; call < 12; call++ {
				id := fmt.Sprintf("call_%d", call)
				var output strings.Builder
				for row := 0; row < 80; row++ {
					fmt.Fprintf(&output, "service %d row %d status %d checked\n", call, row, (call*31+row*17)%97)
				}
				messages = append(messages,
					map[string]interface{}{
						"role": "assistant",
						"tool_calls": []interface{}{map[string]interface{}{
							"id":       id,
							"function": map[string]interface{}{"name": "search_logs", "arguments": fmt.Sprintf(`{"service":"%d"}`, call)},
						}},
					},
					map[string]interface{}{"role": "tool", "tool_call_id": id, "content": output.String()},
				)
				encoded, err := json.Marshal(map[string]interface{}{"messages": messages})
				if err != nil {
					t.Fatal(err)
				}
				var body map[string]interface{}
				if err := json.Unmarshal(encoded, &body); err != nil {
					t.Fatal(err)
				}
				result := NewService().Apply(context.Background(), Request{
					Model:        "model",
					Request:      ParseRequestIR(body, Provenance{}),
					Policy:       tc.policy,
					Capabilities: ModelContextCapabilities{ContextWindow: 4000},
					TokenCounter: HeuristicTokenCounter{},
				})
				if result.Failure != nil {
					t.Fatalf("call %d: Apply() failure = %v", call, result.Failure)
				}
				if result.Plan.OriginalTokens > result.Plan.TargetRequestTokens {
					pressured++
				}
				if result.TokensAfter > result.Plan.TargetRequestTokens {
					t.Fatalf("call %d: %d tokens after compression, target %d", call, result.TokensAfter, result.Plan.TargetRequestTokens)
				}
				sent := body["messages"].([]interface{})
				for index, raw := range messages {
					message := raw.(map[string]interface{})
					if message["role"] != "tool" {
						continue
					}
					got := sent[index].(map[string]interface{})["content"].(string)
					toolID := message["tool_call_id"].(string)
					if previous, ok := compressed[toolID]; ok && got != previous {
						t.Fatalf("call %d rewrote %s again: %d bytes, was %d", call, toolID, len(got), len(previous))
					}
					if got != message["content"] {
						compressed[toolID] = got
					}
				}
			}
			if pressured < 3 {
				t.Fatalf("only %d calls were over the request target; the fixture does not exercise budget pressure", pressured)
			}
		})
	}
}

func TestServiceCompressesJSONToolOutputWhoseSkeletonExceedsItsTarget(t *testing.T) {
	for _, tc := range []struct {
		name         string
		notes        int
		repeats      int
		counter      TokenCounter
		targetTokens int
		overs        []int
	}{
		{name: "long string leaves", notes: 6, repeats: 40, counter: HeuristicTokenCounter{}, targetTokens: 120, overs: []int{200, 400}},
		{name: "string leaves under the target", notes: 1, repeats: 6, counter: HeuristicTokenCounter{}, targetTokens: 120, overs: []int{20, 40}},
		{name: "byte counter", notes: 6, repeats: 40, counter: byteCounter{}, targetTokens: 480, overs: []int{800, 1600}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ids := make([]int, 400)
			for index := range ids {
				ids[index] = 100000 + index*7
			}
			notes := make([]string, tc.notes)
			for index := range notes {
				notes[index] = strings.Repeat(fmt.Sprintf("note %d checked the auth service and found nothing unusual. ", index), tc.repeats)
			}
			output, err := json.Marshal(map[string]interface{}{"ids": ids, "notes": notes})
			if err != nil {
				t.Fatal(err)
			}
			newBody := func() map[string]interface{} {
				return map[string]interface{}{"messages": []interface{}{
					map[string]interface{}{"role": "user", "content": "find the failing auth check"},
					map[string]interface{}{"role": "assistant", "tool_calls": []interface{}{map[string]interface{}{
						"id":       "call_0",
						"function": map[string]interface{}{"name": "search_logs", "arguments": `{"service":"auth"}`},
					}}},
					map[string]interface{}{"role": "tool", "tool_call_id": "call_0", "content": string(output)},
					map[string]interface{}{"role": "user", "content": "what did the auth check find?"},
				}}
			}
			original, _ := tc.counter.CountRequest("model", ParseRequestIR(newBody(), Provenance{}))
			previous := ""
			for _, over := range tc.overs {
				sent := newBody()
				result := NewService().Apply(context.Background(), Request{
					Model:   "model",
					Request: ParseRequestIR(sent, Provenance{}),
					Policy: Policy{
						Mode:    ModeAlways,
						Budget:  Budget{TargetTokens: original - over},
						Targets: Targets{ToolOutputs: TargetPolicy{Mode: TargetExtractive, MinTokens: 100, TargetTokens: tc.targetTokens}},
					},
					TokenCounter: tc.counter,
				})
				if result.Failure != nil {
					t.Fatalf("%d over: Apply() failure = %v", over, result.Failure)
				}
				if result.BlocksCompressed != 1 || result.JSONBlocks != 1 {
					t.Fatalf("%d over: compressed %d blocks, %d JSON; want the tool output compressed as JSON", over, result.BlocksCompressed, result.JSONBlocks)
				}
				if result.TokensAfter > result.Plan.TargetRequestTokens {
					t.Fatalf("%d over: %d tokens after compression, target %d", over, result.TokensAfter, result.Plan.TargetRequestTokens)
				}
				got := sent["messages"].([]interface{})[2].(map[string]interface{})["content"].(string)
				var decoded struct {
					IDs []int `json:"ids"`
				}
				if err := json.Unmarshal([]byte(got), &decoded); err != nil || len(decoded.IDs) != len(ids) {
					t.Fatalf("%d over: compressed tool output lost its structure: err=%v ids=%d", over, err, len(decoded.IDs))
				}
				if previous != "" && got != previous {
					t.Fatalf("%d over: tool output compressed to %d bytes, was %d", over, len(got), len(previous))
				}
				previous = got
			}
		})
	}
}
