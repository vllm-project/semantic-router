package recipesetup

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// DocumentSchema is the version of the setup document `python -m
// cli.recipe_setup_json describe` prints.
const DocumentSchema = "vllm-sr/recipe-setup/v1"

// Document is what a recipe asks its user to bind, as the CLI describes it from
// the recipe and its recommendation style. The Go side never recomposes a
// recipe; it reads this document and hands the bindings back to the CLI.
type Document struct {
	Schema    string     `json:"schema"`
	Recipe    RecipeInfo `json:"recipe"`
	Selection Selection  `json:"selection"`
	Styles    []Style    `json:"styles"`
	Groups    []Group    `json:"groups"`
	Decisions []Decision `json:"decisions"`
	Harnesses []Harness  `json:"harnesses,omitempty"`
}

// RecipeInfo identifies the recipe and the model names it is served under.
type RecipeInfo struct {
	ID          string   `json:"id"`
	Title       string   `json:"title"`
	Summary     string   `json:"summary,omitempty"`
	Version     string   `json:"version"`
	Entrypoint  string   `json:"entrypoint"`
	ModelNames  []string `json:"model_names,omitempty"`
	Description string   `json:"description,omitempty"`
}

// Style is a recommendation style: which models it suggests for each level.
type Style struct {
	ID         string `json:"id"`
	Title      string `json:"title"`
	Summary    string `json:"summary,omitempty"`
	Deployment string `json:"deployment,omitempty"`
}

// GroupKind says whether a group is one of the recipe's levels or a pool a
// decision takes whole.
type GroupKind string

const (
	GroupLevel GroupKind = "level"
	GroupPool  GroupKind = "pool"
)

// Group is a level or a pool: an ordered list of positions, the first the
// first choice. A step's slot <group>.<n> takes the group's n-th bound model,
// or its last when fewer are bound, as the recipes' composer resolves it.
type Group struct {
	ID        string           `json:"id"`
	Kind      GroupKind        `json:"kind"`
	Title     string           `json:"title"`
	Positions []Recommendation `json:"positions"`
	Needs     Needs            `json:"needs"`
}

// Recommendation is the style's model for one position, or an empty Model for
// a position the style leaves to the group's earlier models.
type Recommendation struct {
	Model       string      `json:"model,omitempty"`
	DisplayName string      `json:"display_name,omitempty"`
	Provider    string      `json:"provider,omitempty"`
	Protocol    string      `json:"protocol,omitempty"`
	Facts       *ModelFacts `json:"facts,omitempty"`
	Serve       *Serve      `json:"serve,omitempty"`
}

// Serve is how a style says to run a self-hosted model.
type Serve struct {
	HFID    string `json:"hf_id,omitempty"`
	Port    int    `json:"port,omitempty"`
	Command string `json:"command,omitempty"`
	Link    string `json:"link,omitempty"`
}

// ModelFacts are what the Router reads to decide whether a model can take a
// request: with the recipes' candidate_requirements, a model whose entry does
// not declare tools, image input or its limits is never chosen for one that
// needs them.
type ModelFacts struct {
	DisplayName       string      `json:"display_name,omitempty"`
	ContextWindowSize int         `json:"context_window_size,omitempty"`
	MaxOutputTokens   int         `json:"max_output_tokens,omitempty"`
	Capabilities      []string    `json:"capabilities,omitempty"`
	Modalities        *Modalities `json:"modalities,omitempty"`
}

// Modalities are a model's input and output kinds.
type Modalities struct {
	Input  []string `json:"input,omitempty"`
	Output []string `json:"output,omitempty"`
}

// Needs are what a step asks of its models.
type Needs struct {
	Tools         bool `json:"tools,omitempty"`
	ImageInput    bool `json:"image_input,omitempty"`
	ContextWindow int  `json:"context_window,omitempty"`
}

// Union is the larger of two needs.
func (n Needs) Union(other Needs) Needs {
	n.Tools = n.Tools || other.Tools
	n.ImageInput = n.ImageInput || other.ImageInput
	if other.ContextWindow > n.ContextWindow {
		n.ContextWindow = other.ContextWindow
	}
	return n
}

// DecisionKind says where a decision takes its models.
type DecisionKind string

const (
	// DecisionFresh starts on one step of the recipe's ladder.
	DecisionFresh DecisionKind = "fresh"
	// DecisionMoves moves along the whole ladder.
	DecisionMoves DecisionKind = "moves"
	// DecisionPool takes a pool's models.
	DecisionPool DecisionKind = "pool"
	// DecisionBlocks answers on its own and calls no model, such as a refusal.
	DecisionBlocks DecisionKind = "blocks"
)

// Decision is one of the recipe's decisions and the steps its models come from.
type Decision struct {
	Name        string       `json:"name"`
	Description string       `json:"description,omitempty"`
	Kind        DecisionKind `json:"kind"`
	// Minimum is the algorithm's least number of distinct models; 1 unless
	// the algorithm compares candidates.
	Minimum int    `json:"minimum,omitempty"`
	Steps   []Step `json:"steps"`
}

// Step is a group's models at one effort: its slot first, then its failovers.
type Step struct {
	Group  string   `json:"group"`
	Effort string   `json:"effort,omitempty"`
	Slots  []string `json:"slots"`
	Needs  Needs    `json:"needs"`
}

// Harness is how an agent harness connects once the recipe is active.
type Harness struct {
	ID    string `json:"id"`
	Title string `json:"title"`
	// RouterID is the harness's id in the Router's agent signal.
	RouterID string `json:"router_id,omitempty"`
	// Level is the harness's support level: supported or preview.
	Level   string `json:"level,omitempty"`
	Command string `json:"command"`
	Undo    string `json:"undo,omitempty"`
	Launch  string `json:"launch,omitempty"`
	// Note says what the connect command writes.
	Note string `json:"note,omitempty"`
	Docs string `json:"docs,omitempty"`
}

// Slot is one position of a group.
type Slot struct {
	Group string
	Index int
}

// String is the slot's id, <group>.<n>.
func (s Slot) String() string { return s.Group + "." + strconv.Itoa(s.Index) }

// ParseSlot reads <group> or <group>.<n>; a bare group is its first position.
func ParseSlot(value string) (Slot, error) {
	value = strings.TrimSpace(value)
	group, index, found := strings.Cut(value, ".")
	if group == "" {
		return Slot{}, fmt.Errorf("slot %q names no group", value)
	}
	if !found {
		return Slot{Group: group}, nil
	}
	n, err := strconv.Atoi(index)
	if err != nil || n < 0 {
		return Slot{}, fmt.Errorf("slot %q has no position number", value)
	}
	return Slot{Group: group, Index: n}, nil
}

// Group returns the named group.
func (d *Document) Group(id string) (*Group, bool) {
	for i := range d.Groups {
		if d.Groups[i].ID == id {
			return &d.Groups[i], true
		}
	}
	return nil, false
}

// Validate checks what the Go side relies on: every step's slots name a
// group of the document, and every group has a position.
func (d *Document) Validate() error {
	if d.Schema != DocumentSchema {
		return fmt.Errorf("unsupported recipe setup document %q", d.Schema)
	}
	if strings.TrimSpace(d.Recipe.ID) == "" {
		return errors.New("recipe setup document names no recipe")
	}
	for _, group := range d.Groups {
		if group.ID == "" || len(group.Positions) == 0 {
			return fmt.Errorf("group %q has no position", group.ID)
		}
		if group.Kind != GroupLevel && group.Kind != GroupPool {
			return fmt.Errorf("group %q has an unknown kind %q", group.ID, group.Kind)
		}
	}
	for _, decision := range d.Decisions {
		if decision.Kind == DecisionBlocks {
			continue
		}
		if len(decision.Steps) == 0 {
			return fmt.Errorf("decision %q takes models from no step", decision.Name)
		}
		for _, step := range decision.Steps {
			if _, ok := d.Group(step.Group); !ok {
				return fmt.Errorf("decision %q names unknown group %q", decision.Name, step.Group)
			}
			for _, raw := range step.Slots {
				slot, err := ParseSlot(raw)
				if err != nil {
					return err
				}
				if slot.Group != step.Group {
					return fmt.Errorf("decision %q step on %q names slot %q of another group", decision.Name, step.Group, raw)
				}
			}
		}
	}
	return nil
}
