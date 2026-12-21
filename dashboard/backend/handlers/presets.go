package handlers

import (
	"encoding/json"
	"log"
	"net/http"
	"strings"
)

type PresetModel struct {
	Name string `json:"name"`
	Role string `json:"role"`
}

type PresetInfo struct {
	ID        string        `json:"id"`
	Label     string        `json:"label"`
	Summary   string        `json:"summary"`
	Models    []PresetModel `json:"required_models"`
	RecipeURL string        `json:"recipe_url"`
}

type PresetDeltaRequest struct {
	PresetID string   `json:"preset_id"`
	Models   []string `json:"models"`
}

type PresetDeltaResponse struct {
	PresetID         string        `json:"preset_id"`
	ConfiguredModels []string      `json:"configured_models"`
	MissingModels    []PresetModel `json:"missing_models"`
	Ready            bool          `json:"ready"`
	RecipeURL        string        `json:"recipe_url"`
}

// The Open Weights style's models, every routing recipe's default, each at the first level that lists it.
var openWeightsModels = []PresetModel{
	{Name: "google/gemma-4-e4b-it", Role: "free"},
	{Name: "qwen/qwen3.6-35b-a3b", Role: "fast"},
	{Name: "google/gemma-4-26b-a4b-it", Role: "fast"},
	{Name: "zai/glm-5.3-flash", Role: "general"},
	{Name: "qwen/qwen3.8-27b", Role: "general"},
	{Name: "deepseek/deepseek-v4.1-flash", Role: "strong"},
	{Name: "moonshot/kimi-k2.6", Role: "strong"},
	{Name: "moonshot/kimi-k3", Role: "max"},
}

// The routing recipes' default compositions, as recipes.vllm-sr.ai serves them.
var builtinPresets = []PresetInfo{
	{
		ID:        "software-engineering",
		Label:     "Software Engineering",
		Summary:   "Coding agents and developer chat: strong models plan and review, a general model implements, quick questions stay cheap.",
		Models:    openWeightsModels,
		RecipeURL: "https://recipes.vllm-sr.ai/configs/software-engineering.yaml",
	},
	{
		ID:        "private-assistant",
		Label:     "Private Assistant",
		Summary:   "Personal AI and on-prem teams: everyday and private work stays on the local levels, and only hard or failed work climbs to the strong ones, local or in the cloud.",
		Models:    openWeightsModels,
		RecipeURL: "https://recipes.vllm-sr.ai/configs/private-assistant.yaml",
	},
}

func PresetsHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		data, err := json.Marshal(builtinPresets)
		if err != nil {
			http.Error(w, "Failed to encode response", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if _, err := w.Write(data); err != nil {
			log.Printf("presets: write error: %v", err)
		}
	}
}

func PresetDeltaHandler() http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		var req PresetDeltaRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "Invalid request body", http.StatusBadRequest)
			return
		}

		preset := findPreset(req.PresetID)
		if preset == nil {
			http.Error(w, "Unknown preset ID", http.StatusNotFound)
			return
		}

		configured, missing := computeModelDelta(preset.Models, req.Models)

		data, err := json.Marshal(PresetDeltaResponse{
			PresetID:         preset.ID,
			ConfiguredModels: configured,
			MissingModels:    missing,
			Ready:            len(missing) == 0,
			RecipeURL:        preset.RecipeURL,
		})
		if err != nil {
			http.Error(w, "Failed to encode response", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if _, err := w.Write(data); err != nil {
			log.Printf("presets/delta: write error: %v", err)
		}
	}
}

func findPreset(id string) *PresetInfo {
	for i := range builtinPresets {
		if builtinPresets[i].ID == id {
			return &builtinPresets[i]
		}
	}
	return nil
}

func computeModelDelta(required []PresetModel, userModels []string) (configured []string, missing []PresetModel) {
	have := make(map[string]bool, len(userModels))
	for _, m := range userModels {
		have[strings.ToLower(strings.TrimSpace(m))] = true
	}

	for _, rm := range required {
		if have[strings.ToLower(rm.Name)] {
			configured = append(configured, rm.Name)
		} else {
			missing = append(missing, rm)
		}
	}

	if configured == nil {
		configured = []string{}
	}
	if missing == nil {
		missing = []PresetModel{}
	}

	return configured, missing
}
