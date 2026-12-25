// Package recipesetup holds the Dashboard's setup of a routing recipe started by
// `vllm-sr serve --recipe`: the selection the CLI made, the recipe's decisions
// and model slots, the user's connections and bindings, and the rule that says
// when the recipe may be activated.
//
// While a recipe is set up the Router already runs it, every model a
// placeholder with no transport, so its routing preview works and data-plane
// requests are refused. The Router refuses a setup block in its config, so the
// CLI marks the state with a sidecar beside the runtime config, as it does a
// pending activation.
package recipesetup

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

const markerSuffix = ".recipe-setup.json"

// maxMarkerBytes bounds the read: the marker is a handful of identifiers.
const maxMarkerBytes = 64 << 10

// Selection is what `vllm-sr serve --recipe` resolved: the recipe and the
// choices its link made. It never holds an endpoint or a credential.
type Selection struct {
	Recipe        string `json:"recipe"`
	Title         string `json:"title,omitempty"`
	Version       string `json:"version"`
	Style         string `json:"style"`
	DecisionModel string `json:"decision_model"`
	Platform      string `json:"platform,omitempty"`
	Hardware      string `json:"hardware,omitempty"`
	Harness       string `json:"harness,omitempty"`
	Link          string `json:"link,omitempty"`
	CreatedAt     string `json:"created_at,omitempty"`
}

// MarkerPath is the marker beside a runtime config, as Python's
// Path.with_suffix names it: runtime-config.yaml has
// runtime-config.recipe-setup.json.
func MarkerPath(runtimeConfig string) string {
	return strings.TrimSuffix(runtimeConfig, filepath.Ext(runtimeConfig)) + markerSuffix
}

// ReadMarker returns the selection being set up, or nil when no recipe is.
func ReadMarker(runtimeConfig string) (*Selection, error) {
	file, err := os.Open(MarkerPath(runtimeConfig))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, maxMarkerBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxMarkerBytes {
		return nil, errors.New("recipe setup marker exceeds the size limit")
	}
	var selection Selection
	if err := json.Unmarshal(data, &selection); err != nil {
		return nil, fmt.Errorf("recipe setup marker is not valid JSON")
	}
	if strings.TrimSpace(selection.Recipe) == "" {
		return nil, fmt.Errorf("recipe setup marker names no recipe")
	}
	return &selection, nil
}

// RemoveMarker ends the recipe setup. A marker already gone is not an error.
func RemoveMarker(runtimeConfig string) error {
	err := os.Remove(MarkerPath(runtimeConfig))
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	return err
}
