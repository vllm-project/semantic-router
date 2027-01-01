package forecast

import (
	"encoding/json"
	"math"
	"os"
)

const forecastModelEnv = "VLLM_SR_FORECAST_MODEL"

// Model is an exported HistGBM forecast used by live Predict when present.
type Model struct {
	Version   int                       `json:"version"`
	Kind      string                    `json:"kind"`
	CatFields []string                  `json:"cat_fields"`
	NumFields []string                  `json:"num_fields"`
	Maps      map[string]map[string]int `json:"maps"`
	Heads     map[string]ExportedHead   `json:"heads"`
	Defaults  map[string]float64        `json:"defaults"`
}

// ExportedHead is one HistGBM target.
type ExportedHead struct {
	LogTarget     bool         `json:"log_target"`
	Classifier    bool         `json:"classifier"`
	Baseline      float64      `json:"baseline"`
	BinThresholds [][]float64  `json:"bin_thresholds"`
	MissingBin    int          `json:"missing_bin"`
	Trees         [][]TreeNode `json:"trees"`
}

// TreeNode is one exported HistGBM node.
type TreeNode struct {
	Feature      int     `json:"feature"`
	BinThreshold int     `json:"bin_threshold"`
	Left         int     `json:"left"`
	Right        int     `json:"right"`
	Leaf         bool    `json:"leaf"`
	Value        float64 `json:"value"`
	MissingLeft  bool    `json:"missing_left"`
}

// LoadModel reads an exported forecast model. A missing path returns nil.
func LoadModel(path string) (*Model, error) {
	if path == "" {
		return nil, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var model Model
	if err := json.Unmarshal(data, &model); err != nil {
		return nil, err
	}
	if model.Kind != "" && model.Kind != "histgbm_forecast" {
		return nil, errUnsupportedModel
	}
	return &model, nil
}

// LoadModelFromEnv loads VLLM_SR_FORECAST_MODEL when the variable is set.
func LoadModelFromEnv() *Model {
	model, err := LoadModel(os.Getenv(forecastModelEnv))
	if err != nil {
		return nil
	}
	return model
}

var errUnsupportedModel = errString("unsupported forecast model")

type errString string

func (e errString) Error() string { return string(e) }

func (m *Model) score(headName string, features []float64) (float64, bool) {
	if m == nil {
		return 0, false
	}
	head, ok := m.Heads[headName]
	if !ok || len(head.Trees) == 0 {
		return 0, false
	}
	return scoreHead(head, features), true
}

func scoreHead(head ExportedHead, features []float64) float64 {
	missing := head.MissingBin
	if missing == 0 {
		missing = 255
	}
	bins := make([]int, len(features))
	for i, value := range features {
		if i >= len(head.BinThresholds) {
			bins[i] = missing
			continue
		}
		bins[i] = binIndex(head.BinThresholds[i], value)
	}
	raw := head.Baseline
	for _, tree := range head.Trees {
		raw += walkTree(tree, bins, missing)
	}
	if head.Classifier {
		return 1 / (1 + math.Exp(-raw))
	}
	if head.LogTarget {
		return math.Max(0, math.Expm1(raw))
	}
	return math.Max(0, raw)
}

func binIndex(thresholds []float64, value float64) int {
	lo, hi := 0, len(thresholds)
	for lo < hi {
		mid := (lo + hi) / 2
		if value <= thresholds[mid] {
			hi = mid
		} else {
			lo = mid + 1
		}
	}
	return lo
}

func walkTree(tree []TreeNode, bins []int, missing int) float64 {
	if len(tree) == 0 {
		return 0
	}
	index := 0
	for index >= 0 && index < len(tree) && !tree[index].Leaf {
		node := tree[index]
		bin := missing
		if node.Feature >= 0 && node.Feature < len(bins) {
			bin = bins[node.Feature]
		}
		goLeft := node.MissingLeft
		if bin != missing {
			goLeft = bin <= node.BinThreshold
		}
		if goLeft {
			index = node.Left
		} else {
			index = node.Right
		}
	}
	if index < 0 || index >= len(tree) {
		return 0
	}
	return tree[index].Value
}

func (in Evidence) featureVector(model *Model) []float64 {
	if model == nil {
		return nil
	}
	values := make([]float64, 0, len(model.CatFields)+len(model.NumFields))
	cats := map[string]string{
		"harness":          in.Harness,
		"model":            in.ModelName,
		"request_class":    in.RequestClass,
		"turn_kind":        in.TurnKind,
		"reasoning_effort": in.ReasoningEffort,
		"last_tool_name":   in.LastToolName,
	}
	for _, field := range model.CatFields {
		table := model.Maps[field]
		key := cats[field]
		if index, ok := table[key]; ok {
			values = append(values, float64(index))
		} else {
			values = append(values, float64(len(table)))
		}
	}
	nums := map[string]float64{
		"in_tool_loop":               boolFloat(in.SpentInstructionRequests > 0 || in.InToolLoop),
		"first_turn":                 boolFloat(in.TurnIndex == 0),
		"n_messages":                 float64(in.NMessages),
		"n_tool_results":             float64(in.NToolResults),
		"turn_index":                 float64(in.TurnIndex),
		"prompt_tokens":              float64(in.InputTokens),
		"prompt_chars":               in.PromptChars,
		"cached_prompt_tokens":       float64(in.CachedPromptTokens),
		"last_len":                   in.LastLen,
		"user_len":                   in.UserLen,
		"prev_completion":            prevCompletion(in.PrevCompletion),
		"last_tool_chars":            in.LastToolChars,
		"text_len":                   in.TextLen,
		"newly_append_tokens":        newlyAppend(in),
		"n_user_messages":            float64(in.NUserMessages),
		"n_offered_tools":            float64(in.NOfferedTools),
		"n_trace_steps":              float64(in.NTraceSteps),
		"spent_instruction_requests": float64(in.SpentInstructionRequests),
		"session_history_len":        float64(len(in.InstructionRequests)),
	}
	if in.InputTokens > 0 {
		nums["cache_ratio"] = float64(in.CachedPromptTokens) / float64(in.InputTokens)
	}
	for _, field := range model.NumFields {
		values = append(values, nums[field])
	}
	return values
}

func boolFloat(v bool) float64 {
	if v {
		return 1
	}
	return 0
}

func prevCompletion(value *float64) float64 {
	if value == nil {
		return -1
	}
	return *value
}

func newlyAppend(in Evidence) float64 {
	if in.NewlyAppendTokens > 0 {
		return in.NewlyAppendTokens
	}
	remain := in.InputTokens - in.CachedPromptTokens
	if remain < 0 {
		return 0
	}
	return float64(remain)
}
