package classification

import (
	"fmt"
	"slices"
	"sync"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

// A deployment whose card limits the images of a request gets the newest that
// many; for a coverage: full rule the older ones are unread input.
func TestARuleSendsADeploymentTheNewestImagesItsCardTakes(t *testing.T) {
	cfg := &config.RouterConfig{}
	cfg.ModelDeployments = map[string]config.ModelDeployment{
		"vision": {Provider: config.ModelRuntimeProvider, Endpoint: "http://127.0.0.1:1"},
		"d3":     {Provider: config.ModelRuntimeProvider, Endpoint: "http://127.0.0.1:1"},
	}
	classifier := &Classifier{Config: cfg, decisionCards: map[string]modelservice.ModelCard{
		"vision": {Modalities: []string{"text", "image"}, MaxImages: 3},
		"d3":     {Modalities: []string{"text", "image"}},
	}}
	rule := func(name, deployment, coverage string) askedRule {
		return systemOneAsked(config.SystemOneRule{
			Name: name, Deployment: deployment, Coverage: coverage,
			Question: config.SystemOneQuestion{Type: config.SystemOneQuestionNoul, Instructions: "Does the image show a chart?"},
			Input:    config.SystemOneInput{Image: true},
		})
	}
	images := []string{"earlier-1", "earlier-2", "current-1", "current-2"}
	for name, tc := range map[string]struct {
		deployment     string
		images, sent   []string
		unreadWhenFull string
	}{
		"more than the card takes": {deployment: "vision", images: images, sent: images[1:], unreadWhenFull: unreadImage},
		"as many as it takes":      {deployment: "vision", images: images[:3], sent: images[:3]},
		"no count on the card":     {deployment: "d3", images: images, sent: images},
	} {
		t.Run(name, func(t *testing.T) {
			reading := systemOneReading{request: "Compare the charts.", images: tc.images}
			rules := []askedRule{
				rule("best_effort", tc.deployment, config.SystemOneCoverageTruncate),
				rule("full", tc.deployment, config.SystemOneCoverageFull),
			}
			calls, scans := classifier.systemOneCalls(rules, reading)
			if len(scans) != 0 {
				t.Fatalf("%d scans, want none", len(scans))
			}
			asked := map[string]bool{}
			for _, call := range calls {
				if call.deployment != tc.deployment || !slices.Equal(call.request.Images, tc.sent) {
					t.Fatalf("%s was sent %v, want %v", call.deployment, call.request.Images, tc.sent)
				}
				for _, rule := range call.rules {
					asked[rule.rule.Name] = true
					want := ""
					if rule.rule.FullCoverage() {
						want = tc.unreadWhenFull
					}
					if rule.unread != want {
						t.Fatalf("%s: unread %q, want %q", rule.rule.Name, rule.unread, want)
					}
				}
			}
			if !asked["best_effort"] || !asked["full"] {
				t.Fatalf("rules asked: %v", asked)
			}
			if !slices.Equal(reading.images, tc.images) {
				t.Fatalf("the reading's images changed: %v", reading.images)
			}
		})
	}
}

// In a chain, each attempt gets the newest images its own deployment takes.
func TestAChainSendsEachDeploymentTheNewestImagesItsCardTakes(t *testing.T) {
	images := make([]string, 4)
	for i := range images {
		images[i] = fmt.Sprintf("data:image/png;base64,AAA%c", 'A'+i)
	}
	for name, tc := range map[string]struct {
		head, backup string
		fullUnread   bool
	}{
		"the backup takes fewer": {head: "d3", backup: "vision", fullUnread: true},
		"the backup takes all":   {head: "vision", backup: "d3"},
	} {
		t.Run(name, func(t *testing.T) {
			cfg := &config.RouterConfig{}
			cfg.ModelDeployments = map[string]config.ModelDeployment{
				tc.head:   {Provider: config.ModelRuntimeProvider, Fallbacks: []string{tc.backup}},
				tc.backup: {Provider: config.ModelRuntimeProvider},
			}
			decider := newFakeDecider(map[string]modelservice.Answer{
				"systemone:best_effort": {Type: "noul", Noul: 0.9},
				"systemone:full":        {Type: "noul", Noul: 0.9, InputCoverage: "complete"},
			})
			decider.failures[tc.head] = modelservice.ErrUnavailable
			surfaces := []string{"decisions"}
			classifier := &Classifier{Config: cfg, decisionCards: map[string]modelservice.ModelCard{
				"vision": {Surfaces: surfaces, Modalities: []string{"text", "image"}, MaxImages: 3},
				"d3":     {Surfaces: surfaces, Modalities: []string{"text", "image"}},
			}}
			classifier.SetDecisionDecider(decider)
			rule := func(name, coverage string) askedRule {
				return systemOneAsked(config.SystemOneRule{
					Name: name, Deployment: tc.head, Coverage: coverage, OnUnscanned: config.SystemOneUnscannedUnknown,
					Question: config.SystemOneQuestion{Type: config.SystemOneQuestionNoul, Instructions: "Does the image show a chart?"},
					Input:    config.SystemOneInput{Image: true},
				})
			}
			results := newSignalResults()
			classifier.askSystemOneRules(t.Context(), results, &sync.Mutex{},
				[]askedRule{rule("best_effort", config.SystemOneCoverageTruncate), rule("full", config.SystemOneCoverageFull)},
				systemOneReading{request: "Compare the charts.", images: images})

			if sent := decider.requests["vision"].Images; !slices.Equal(sent, images[1:]) {
				t.Fatalf("vision was sent %v, want the newest three", sent)
			}
			if sent := decider.requests["d3"].Images; !slices.Equal(sent, images) {
				t.Fatalf("d3 was sent %v, want all four", sent)
			}
			if by := results.SignalDeployments["systemone:best_effort"]; by != tc.backup {
				t.Fatalf("best_effort answered by %q, want %q; errors %v", by, tc.backup, results.SignalErrors)
			}
			fullError, fullBy := results.SignalErrors["systemone:full"], results.SignalDeployments["systemone:full"]
			if tc.fullUnread && (fullError != systemOneSignalErrorPrefix+unreadImage || fullBy != "") {
				t.Fatalf("full: error %q, answered by %q; want it unread", fullError, fullBy)
			}
			if !tc.fullUnread && (fullError != "" || fullBy != tc.backup) {
				t.Fatalf("full: error %q, answered by %q; want %q's answer", fullError, fullBy, tc.backup)
			}
		})
	}
}
