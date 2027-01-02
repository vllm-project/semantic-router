package recipesetup

import (
	"fmt"
	"slices"
	"sort"
	"strings"
)

// PositionState is how far a slot's model is from serving.
type PositionState string

const (
	PositionUnbound  PositionState = "unbound"
	PositionUntested PositionState = "untested"
	PositionFailing  PositionState = "failing"
	PositionLacks    PositionState = "lacks_capability"
	// PositionNotOnSource is a model its source's list doesn't have, which no
	// test reply showed the source serves.
	PositionNotOnSource PositionState = "not_on_source"
	PositionLive        PositionState = "live"
)

// DecisionState is how far a decision is from serving.
type DecisionState string

const (
	DecisionReady       DecisionState = "ready"
	DecisionExempt      DecisionState = "exempt"
	DecisionNeedsModel  DecisionState = "needs_model"
	DecisionUntested    DecisionState = "untested"
	DecisionFailing     DecisionState = "failing"
	DecisionLacks       DecisionState = "lacks_capability"
	DecisionNotOnSource DecisionState = "not_on_source"
)

// Readiness is the activation rule applied to a recipe's bindings: each
// decision that calls a model needs max(1, minimum) distinct live models among
// its steps. A model is live when it is bound, its source lists it (or answers
// a test call as it), its test calls passed, and it has what its group needs.
// A step whose group has no live model is skipped.
type Readiness struct {
	Ready       int  `json:"ready"`
	Total       int  `json:"total"`
	Exempt      int  `json:"exempt"`
	CanActivate bool `json:"can_activate"`
	// SingleModel counts the ready decisions with one live model, which have
	// no fallback; a warning, not a blocker.
	SingleModel int                 `json:"single_model"`
	Groups      []GroupReadiness    `json:"groups"`
	Decisions   []DecisionReadiness `json:"decisions"`
	// Published are the names activation publishes the recipe under; a name a
	// live model also takes is left out and listed in NameClashes.
	Published   []string    `json:"published,omitempty"`
	NameClashes []NameClash `json:"name_clashes,omitempty"`
	// Blocker says what keeps activation back besides the decisions.
	Blocker string `json:"blocker,omitempty"`
}

// NameClash is a name the recipe would be published under that a live model
// also takes, as its name in the config or as its id at its source. The
// Router can't tell the two apart, so the recipe is published without it.
type NameClash struct {
	Name       string `json:"name"`
	Connection string `json:"connection"`
	Model      string `json:"model"`
}

// GroupReadiness is a group's positions and what each one serves.
type GroupReadiness struct {
	ID        string              `json:"id"`
	Positions []PositionReadiness `json:"positions"`
	Live      int                 `json:"live"`
}

// PositionReadiness is one slot: its recommendation, its binding, and whether
// it serves.
type PositionReadiness struct {
	Slot     string        `json:"slot"`
	State    PositionState `json:"state"`
	Binding  *Binding      `json:"binding,omitempty"`
	Missing  []string      `json:"missing,omitempty"`
	Warnings []string      `json:"warnings,omitempty"`
	Detail   string        `json:"detail,omitempty"`
	// Listing says whether the bound model's source lists it.
	Listing Listing `json:"listing,omitempty"`
	// AnsweredBy is the model that answered the test call when it wasn't the
	// one asked for.
	AnsweredBy string `json:"answered_by,omitempty"`
	// Note explains a live model's test in plain words.
	Note string `json:"note,omitempty"`
}

// DecisionReadiness is one decision under the rule.
type DecisionReadiness struct {
	Name   string        `json:"name"`
	State  DecisionState `json:"state"`
	Live   int           `json:"live"`
	Needed int           `json:"needed"`
	// SingleModel marks a ready decision with one live model: a failed call
	// has no other model to fall back to.
	SingleModel bool            `json:"single_model,omitempty"`
	Steps       []StepReadiness `json:"steps,omitempty"`
	Reason      string          `json:"reason,omitempty"`
}

// StepReadiness is a step's models once its slots resolve, or why it is
// skipped.
type StepReadiness struct {
	Group   string   `json:"group"`
	Effort  string   `json:"effort,omitempty"`
	Models  []string `json:"models,omitempty"`
	Skipped bool     `json:"skipped,omitempty"`
}

// ModelKey identifies a bound model across slots: the same model of the same
// connection in the same API format is one candidate.
func ModelKey(binding Binding) string {
	return binding.Connection + "/" + binding.Model + "@" + binding.APIFormat
}

// Evaluate applies the rule. recipe may be nil for a recipe with no bindings.
func Evaluate(doc *Document, draft *Draft, recipe *RecipeDraft) Readiness {
	bindings := map[string]Binding{}
	if recipe != nil {
		bindings = recipe.Bindings
	}
	result := Readiness{}
	live := map[string][]Binding{}
	stateOf := map[string]PositionState{}
	for _, group := range doc.Groups {
		view := GroupReadiness{ID: group.ID}
		for index := range group.Positions {
			slot := Slot{Group: group.ID, Index: index}.String()
			position := assessPosition(slot, group.Needs, bindings, draft)
			if position.State == PositionLive {
				live[group.ID] = append(live[group.ID], *position.Binding)
				view.Live++
			}
			stateOf[slot] = position.State
			view.Positions = append(view.Positions, position)
		}
		result.Groups = append(result.Groups, view)
	}

	for _, decision := range doc.Decisions {
		if decision.Kind == DecisionBlocks {
			result.Exempt++
			result.Decisions = append(result.Decisions, DecisionReadiness{
				Name: decision.Name, State: DecisionExempt,
				Reason: "answers on its own and calls no model",
			})
			continue
		}
		result.Total++
		view := DecisionReadiness{Name: decision.Name, Needed: max(1, decision.Minimum)}
		distinct := map[string]bool{}
		for _, step := range decision.Steps {
			resolved := resolveStep(step, live[step.Group])
			stepView := StepReadiness{Group: step.Group, Effort: step.Effort, Skipped: len(resolved) == 0}
			for _, binding := range resolved {
				key := ModelKey(binding)
				distinct[key] = true
				stepView.Models = append(stepView.Models, key)
			}
			view.Steps = append(view.Steps, stepView)
		}
		view.Live = len(distinct)
		if view.Live >= view.Needed {
			view.State = DecisionReady
			result.Ready++
			if view.Live == 1 {
				view.SingleModel = true
				result.SingleModel++
			}
		} else {
			view.State, view.Reason = shortfall(decision, view, stateOf, doc)
		}
		result.Decisions = append(result.Decisions, view)
	}
	result.Published, result.NameClashes = publishPlan(doc, live)
	result.CanActivate = result.Ready == result.Total
	if len(result.Published) == 0 && len(result.NameClashes) > 0 {
		result.CanActivate = false
		result.Blocker = fmt.Sprintf(
			"Every name the recipe is published under is also the name of a model at your sources (%s). Bind other models, or connect the source again under another name.",
			result.NameClashes[0].Model)
	}
	return result
}

// LiveBindings are the distinct live models of a readiness, in slot order.
func LiveBindings(readiness Readiness) []Binding {
	var live []Binding
	seen := map[string]bool{}
	for _, group := range readiness.Groups {
		for _, position := range group.Positions {
			if position.State != PositionLive || position.Binding == nil || seen[ModelKey(*position.Binding)] {
				continue
			}
			seen[ModelKey(*position.Binding)] = true
			live = append(live, *position.Binding)
		}
	}
	return live
}

// ConfigModelNames names each live model in the Router's config by its
// source, <connection>/<model>, so no model takes a name the Router
// publishes; its id at the source stays its provider_model_id. The same model
// in a second API format has the format in its name.
func ConfigModelNames(live []Binding) map[string]string {
	sorted := slices.Clone(live)
	sort.SliceStable(sorted, func(i, j int) bool { return ModelKey(sorted[i]) < ModelKey(sorted[j]) })
	names := map[string]string{}
	used := map[string]bool{}
	for _, binding := range sorted {
		key := ModelKey(binding)
		if _, named := names[key]; named {
			continue
		}
		name := binding.Connection + "/" + binding.Model
		if used[name] {
			name = binding.Connection + "-" + strings.ReplaceAll(binding.APIFormat, "_", "-") + "/" + binding.Model
		}
		used[name] = true
		names[key] = name
	}
	return names
}

// publishPlan is the recipe's names without those a live model takes, as its
// config name or its provider_model_id: the Router refuses an entrypoint
// name that is already a model's, so the composer leaves such a name out.
func publishPlan(doc *Document, live map[string][]Binding) ([]string, []NameClash) {
	names := doc.Recipe.ModelNames
	if len(names) == 0 && doc.Recipe.Entrypoint != "" {
		names = []string{doc.Recipe.Entrypoint}
	}
	var bindings []Binding
	for _, group := range doc.Groups {
		bindings = append(bindings, live[group.ID]...)
	}
	configNames := ConfigModelNames(bindings)
	taken := map[string]Binding{}
	for _, binding := range bindings {
		for _, name := range []string{configNames[ModelKey(binding)], binding.Model} {
			if _, seen := taken[name]; !seen {
				taken[name] = binding
			}
		}
	}
	var published []string
	var clashes []NameClash
	for _, name := range names {
		if binding, clash := taken[name]; clash {
			clashes = append(clashes, NameClash{Name: name, Connection: binding.Connection, Model: binding.Model})
			continue
		}
		published = append(published, name)
	}
	return published, clashes
}

// resolveStep is the composer's rule: slot n takes the group's n-th live
// model, or its last when fewer are live; models repeat once.
func resolveStep(step Step, live []Binding) []Binding {
	if len(live) == 0 {
		return nil
	}
	var resolved []Binding
	for _, raw := range step.Slots {
		slot, err := ParseSlot(raw)
		if err != nil {
			continue
		}
		binding := live[min(slot.Index, len(live)-1)]
		if !slices.ContainsFunc(resolved, func(b Binding) bool { return ModelKey(b) == ModelKey(binding) }) {
			resolved = append(resolved, binding)
		}
	}
	return resolved
}

// assessPosition says whether one slot's model serves, and if not, why.
func assessPosition(slot string, needs Needs, bindings map[string]Binding, draft *Draft) PositionReadiness {
	binding, bound := bindings[slot]
	if !bound {
		return PositionReadiness{Slot: slot, State: PositionUnbound}
	}
	view := PositionReadiness{Slot: slot, Binding: &binding}
	connection, ok := draft.Connection(binding.Connection)
	if !ok {
		view.State = PositionUnbound
		view.Detail = fmt.Sprintf("connection %q was removed", binding.Connection)
		return view
	}
	if !IsChatFormat(binding.APIFormat) {
		view.State = PositionLacks
		view.Missing = []string{"api_format"}
		view.Detail = fmt.Sprintf("%s is not a Chat API", binding.APIFormat)
		return view
	}
	view.Listing = ListingOf(*connection, binding.Model)
	test, tested := draft.Test(binding.Connection, binding.Model, binding.APIFormat)
	answered := tested && test.Reply.OK
	other, byOther := "", false
	if answered {
		other, byOther = OtherAnswerer(test, binding.Model)
		view.AnsweredBy = other
	}
	// A gateway may answer a name it doesn't serve with a model of its own,
	// so only a model the source lists, or one whose reply names it, is live.
	if view.Listing == ListingNotListed && (!answered || !AnsweredAsAsked(test, binding.Model)) {
		view.State = PositionNotOnSource
		view.Detail = fmt.Sprintf("%s doesn't list %s", connection.Name, binding.Model)
		if byOther {
			view.Detail += fmt.Sprintf("; its test call was answered by %s, not %s", other, binding.Model)
		}
		return view
	}
	if !tested {
		view.State = PositionUntested
		return view
	}
	if !test.Reply.OK {
		view.State = PositionFailing
		view.Detail = test.Reply.Message
		return view
	}
	switch {
	case byOther && view.Listing == ListingListed:
		view.Note = fmt.Sprintf("answered by %s: %s lists %s and answers it with its own model", other, connection.Name, binding.Model)
	case byOther:
		view.State = PositionFailing
		view.Detail = fmt.Sprintf("answered by %s, not %s", other, binding.Model)
		return view
	case view.Listing == ListingUnknown && !AnsweredAsAsked(test, binding.Model):
		view.State = PositionFailing
		view.Detail = fmt.Sprintf("%s lists no models, and its reply doesn't say which model answered", connection.Name)
		return view
	case view.Listing == ListingNotListed:
		view.Note = fmt.Sprintf("not on %s's list, but it answered as %s", connection.Name, binding.Model)
	}
	if needs.Tools && !shown(test.Tools, hasCapability(binding.Facts, "tools")) {
		view.Missing = append(view.Missing, "tools")
	}
	if needs.ImageInput && !shown(test.Image, takesImages(binding.Facts)) {
		view.Missing = append(view.Missing, "image_input")
	}
	// The recipes' candidate_requirements route only to a model whose
	// context window is known.
	if binding.Facts.ContextWindowSize <= 0 {
		view.Missing = append(view.Missing, "context_window")
	}
	if len(view.Missing) > 0 {
		view.State = PositionLacks
		view.Detail = "needs " + strings.Join(view.Missing, " and ")
		return view
	}
	if needs.ContextWindow > 0 && binding.Facts.ContextWindowSize > 0 && binding.Facts.ContextWindowSize < needs.ContextWindow {
		view.Warnings = append(view.Warnings, fmt.Sprintf(
			"its context window (%d tokens) is smaller than the %d this level's requests can need", binding.Facts.ContextWindowSize, needs.ContextWindow))
	}
	view.State = PositionLive
	return view
}

// shortfall names what keeps a decision from serving, worst first: nothing
// bound, then a failing or lacking model, then an untested one.
func shortfall(decision Decision, view DecisionReadiness, stateOf map[string]PositionState, doc *Document) (DecisionState, string) {
	seen := map[PositionState]bool{}
	for _, step := range decision.Steps {
		group, ok := doc.Group(step.Group)
		if !ok {
			continue
		}
		for index := range group.Positions {
			seen[stateOf[Slot{Group: step.Group, Index: index}.String()]] = true
		}
	}
	missing := view.Needed - view.Live
	plural := ""
	if missing > 1 {
		plural = "s"
	}
	switch {
	case seen[PositionNotOnSource]:
		return DecisionNotOnSource, fmt.Sprintf("needs %d more live model%s: a bound model isn't on its source", missing, plural)
	case seen[PositionFailing]:
		return DecisionFailing, fmt.Sprintf("needs %d more live model%s: a bound model fails its test call", missing, plural)
	case seen[PositionLacks]:
		return DecisionLacks, fmt.Sprintf("needs %d more live model%s: a bound model lacks what its step needs", missing, plural)
	case seen[PositionUntested]:
		return DecisionUntested, fmt.Sprintf("needs %d more live model%s: test the bound models", missing, plural)
	default:
		return DecisionNeedsModel, fmt.Sprintf("needs %d model%s bound to its steps", missing, plural)
	}
}

// IsChatFormat reports a Chat API: the only kind a routed chat request can use.
func IsChatFormat(apiFormat string) bool {
	switch apiFormat {
	case "chat_completions", "responses", "messages":
		return true
	}
	return false
}

// shown is what a test call's probe showed, else what the facts declare.
func shown(probe *ProbeOutcome, declared bool) bool {
	if probe != nil {
		return probe.OK
	}
	return declared
}

func hasCapability(facts ModelFacts, capability string) bool {
	return slices.Contains(facts.Capabilities, capability)
}

func takesImages(facts ModelFacts) bool {
	if hasCapability(facts, "vision") {
		return true
	}
	return facts.Modalities != nil && slices.Contains(facts.Modalities.Input, "image")
}
