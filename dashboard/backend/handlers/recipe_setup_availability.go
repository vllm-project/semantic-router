package handlers

import (
	"slices"
	"sort"
	"sync"

	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const maxGroupSuggestions = 6

// RecommendationAvailability is where a position's recommended model is
// listed: on some connection (listed), on none of connections that all list
// their models (not_listed), or unknown while a connection gave no list.
type RecommendationAvailability struct {
	Listing recipesetup.Listing `json:"listing"`
	On      []ListedModel       `json:"on,omitempty"`
}

// ListedModel is a model as a connection lists it.
type ListedModel struct {
	Connection string `json:"connection"`
	Model      string `json:"model"`
}

// ModelSuggestion is a listed model offered to replace a group's
// recommendation: one whose card meets the group's needs (fits), whose test
// call will tell (unknown), or whose context window is below the need.
type ModelSuggestion struct {
	Connection  string                  `json:"connection"`
	Model       string                  `json:"model"`
	Catalog     string                  `json:"catalog,omitempty"`
	Fit         string                  `json:"fit"`
	Facts       *recipesetup.ModelFacts `json:"facts,omitempty"`
	Recommended bool                    `json:"recommended,omitempty"`
}

// ListedRecommendation is a listed model the style recommends, with the
// positions it fills.
type ListedRecommendation struct {
	Model string   `json:"model"`
	Slots []string `json:"slots"`
}

const (
	suggestionFits         = "fits"
	suggestionUnknown      = "unknown"
	suggestionSmallContext = "small_context"
)

var decisionModelIDs = sync.OnceValue(func() []string {
	var ids []string
	for _, model := range routerconfig.DecisionCatalog() {
		ids = append(ids, model.ID)
	}
	return ids
})

// isDecisionModel reports a System One decision model, which answers routing
// questions and never a chat request.
func isDecisionModel(model string) bool {
	_, decision := recipesetup.ListedAs(decisionModelIDs(), model)
	return decision
}

// recipeSetupAvailability compares each recommendation with what the
// connections list, and offers each group the listed models that can take
// its place.
type recipeSetupAvailability struct {
	recommendations map[string]RecommendationAvailability
	suggestions     map[string][]ModelSuggestion
	recommended     map[string][]ListedRecommendation
	notListed       map[string][]string
	decisionModels  map[string][]string
}

func availabilityOf(registry *modelcatalog.Registry, doc *recipesetup.Document, draft *recipesetup.Draft) recipeSetupAvailability {
	result := recipeSetupAvailability{
		recommendations: map[string]RecommendationAvailability{},
		suggestions:     map[string][]ModelSuggestion{},
		recommended:     map[string][]ListedRecommendation{},
		notListed:       map[string][]string{},
		decisionModels:  map[string][]string{},
	}
	if registry == nil || len(draft.Connections) == 0 {
		return result
	}
	unlisted := false
	for _, connection := range draft.Connections {
		unlisted = unlisted || len(connection.Models) == 0
	}
	// listedFor[group] holds the listed ids of the group's recommendations.
	listedFor := map[string]map[string]bool{}
	for _, group := range doc.Groups {
		listedFor[group.ID] = map[string]bool{}
		for index, recommendation := range group.Positions {
			if recommendation.Model == "" {
				continue
			}
			slot := recipesetup.Slot{Group: group.ID, Index: index}.String()
			availability := RecommendationAvailability{Listing: recipesetup.ListingNotListed}
			for _, connection := range draft.Connections {
				provider, _ := registry.Provider(connection.Provider)
				if listed, _, ok := listedRecommendation(provider, connection.Models, recommendation.Model); ok {
					availability.On = append(availability.On, ListedModel{Connection: connection.ID, Model: listed})
					listedFor[group.ID][connection.ID+"\x00"+listed] = true
				}
			}
			switch {
			case len(availability.On) > 0:
				availability.Listing = recipesetup.ListingListed
			case unlisted:
				availability.Listing = recipesetup.ListingUnknown
			}
			result.recommendations[slot] = availability
		}
	}
	for _, connection := range draft.Connections {
		if len(connection.Models) == 0 {
			continue
		}
		result.recommended[connection.ID], result.notListed[connection.ID] = connectionMatches(doc, result.recommendations, connection.ID)
		for _, model := range connection.Models {
			if isDecisionModel(model) {
				result.decisionModels[connection.ID] = append(result.decisionModels[connection.ID], model)
			}
		}
	}
	for _, group := range doc.Groups {
		result.suggestions[group.ID] = groupSuggestions(registry, group, draft, listedFor[group.ID])
	}
	return result
}

// connectionMatches lists what a connection serves of the recommendations,
// and the recommended models it doesn't list.
func connectionMatches(doc *recipesetup.Document, recommendations map[string]RecommendationAvailability, connectionID string) ([]ListedRecommendation, []string) {
	slots := map[string][]string{}
	served := map[string]bool{}
	var missing []string
	for _, group := range doc.Groups {
		for index, recommendation := range group.Positions {
			slot := recipesetup.Slot{Group: group.ID, Index: index}.String()
			availability, ok := recommendations[slot]
			if !ok {
				continue
			}
			found := false
			for _, listed := range availability.On {
				if listed.Connection == connectionID {
					slots[listed.Model] = append(slots[listed.Model], slot)
					served[recommendation.Model] = true
					found = true
				}
			}
			if !found && !slices.Contains(missing, recommendation.Model) {
				missing = append(missing, recommendation.Model)
			}
		}
	}
	missing = slices.DeleteFunc(missing, func(model string) bool { return served[model] })
	matches := make([]ListedRecommendation, 0, len(slots))
	for model, modelSlots := range slots {
		matches = append(matches, ListedRecommendation{Model: model, Slots: modelSlots})
	}
	sort.Slice(matches, func(i, j int) bool { return matches[i].Model < matches[j].Model })
	return matches, missing
}

// groupSuggestions are the listed models that can fill a group: its
// recommendations' listed ids first, then models whose card meets its needs,
// then models the test call will judge. A model a card shows lacks tools or
// image input the group needs, a decision model, and a model whose test call
// failed are left out.
func groupSuggestions(registry *modelcatalog.Registry, group recipesetup.Group, draft *recipesetup.Draft, recommended map[string]bool) []ModelSuggestion {
	var ranked [4][]ModelSuggestion
	for _, connection := range draft.Connections {
		provider, _ := registry.Provider(connection.Provider)
		for _, model := range connection.Models {
			if isDecisionModel(model) || failedTest(draft, connection.ID, model) {
				continue
			}
			suggestion := ModelSuggestion{Connection: connection.ID, Model: model, Fit: suggestionUnknown}
			suggestion.Catalog = listedModelCard(registry, provider, model)
			if suggestion.Catalog != "" {
				facts := cardFacts(registry, suggestion.Catalog)
				suggestion.Facts = &facts
				if (group.Needs.Tools && !hasFactsCapability(facts, "tools")) || (group.Needs.ImageInput && !factsTakeImages(facts)) {
					continue
				}
				suggestion.Fit = suggestionFits
			} else if window := connection.ModelContext[model]; window > 0 {
				suggestion.Facts = &recipesetup.ModelFacts{ContextWindowSize: window}
			}
			if window := factsWindow(suggestion.Facts); group.Needs.ContextWindow > 0 && window > 0 && window < group.Needs.ContextWindow {
				suggestion.Fit = suggestionSmallContext
			}
			rank := map[string]int{suggestionFits: 1, suggestionUnknown: 2, suggestionSmallContext: 3}[suggestion.Fit]
			if recommended[connection.ID+"\x00"+model] {
				suggestion.Recommended = true
				rank = 0
			}
			ranked[rank] = append(ranked[rank], suggestion)
		}
	}
	suggestions := []ModelSuggestion{}
	for _, tier := range ranked {
		for _, suggestion := range tier {
			if len(suggestions) == maxGroupSuggestions {
				return suggestions
			}
			suggestions = append(suggestions, suggestion)
		}
	}
	return suggestions
}

// listedModelCard is the catalog card of a listed model: the provider
// catalog's mapping of its id, else a card with its own id.
func listedModelCard(registry *modelcatalog.Registry, provider modelcatalog.ProviderDefinition, model string) string {
	for _, served := range provider.Models {
		if served.ID == model {
			return served.Catalog
		}
	}
	if _, carded := registry.Model(model); carded {
		return model
	}
	return ""
}

func failedTest(draft *recipesetup.Draft, connection, model string) bool {
	for _, test := range draft.Tests {
		if test.Connection == connection && test.Model == model && !test.Reply.OK {
			return true
		}
	}
	return false
}

func hasFactsCapability(facts recipesetup.ModelFacts, capability string) bool {
	return slices.Contains(facts.Capabilities, capability)
}

func factsTakeImages(facts recipesetup.ModelFacts) bool {
	return hasFactsCapability(facts, "vision") || (facts.Modalities != nil && slices.Contains(facts.Modalities.Input, "image"))
}

func factsWindow(facts *recipesetup.ModelFacts) int {
	if facts == nil {
		return 0
	}
	return facts.ContextWindowSize
}
