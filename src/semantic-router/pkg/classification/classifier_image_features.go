package classification

import (
	"context"
	"strings"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func (c *Classifier) recordImageFeatureEvidence(ctx context.Context, images []string, results *SignalResults, mu *sync.Mutex) {
	for _, score := range c.Config.Projections.Scores {
		for _, input := range score.Inputs {
			if input.Weight != 0 && strings.EqualFold(input.Type, config.ProjectionInputImageFeatures) {
				writeImageFeatureEvidence(ctx, images, results, mu)
				return
			}
		}
	}
}

func writeImageFeatureEvidence(ctx context.Context, images []string, results *SignalResults, mu *sync.Mutex) {
	features := aggregateImageFeatures(ctx, images)
	mu.Lock()
	defer mu.Unlock()
	canceled := ctx.Err() != nil
	for feature, name := range config.ImageFeatureNames() {
		key := signalConfidenceKey(config.ProjectionInputImageFeatures, name)
		if features.known[feature] && !canceled {
			results.SignalValues[key] = features.value[feature]
		} else {
			results.SignalErrors[key] = "image_features_unavailable"
		}
	}
}
