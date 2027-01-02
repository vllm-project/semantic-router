package modelservice

import (
	"context"
	"fmt"
	"hash/maphash"
	"slices"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// DecisionMedia contains validated data URLs for one deployment. It is ephemeral
// request data and must never be included in diagnostics or replay records.
type (
	DecisionMedia struct {
		Images, Videos []string
		identity       *mediaIdentity
	}
	decisionMediaKey struct{}
)

// mediaIdentity is what a request's attachments are to fusion and the result
// cache: a 128-bit hash of them, like the cache's own. Every call of a request
// carries the same attachments, so they share one identity, hashed when the
// first of them needs it.
type mediaIdentity struct {
	images, videos []string
	once           sync.Once
	key            [2]uint64
}

// mediaKey identifies the request's attachments. An identity of others, left
// from before the request's were set, is not used: comparing them costs
// nothing while they are the same strings.
func (r Request) mediaKey() [2]uint64 {
	if len(r.Images)+len(r.Videos) == 0 {
		return [2]uint64{}
	}
	identity := r.media
	if identity == nil || !slices.Equal(identity.images, r.Images) || !slices.Equal(identity.videos, r.Videos) {
		identity = &mediaIdentity{images: r.Images, videos: r.Videos}
	}
	identity.once.Do(func() { identity.key = hashMedia(identity.images, identity.videos) })
	return identity.key
}

// hashMedia hashes attachments with the cache's two seeds, each whole string
// at once: fed in pieces, a hash reads these sizes several times slower.
func hashMedia(images, videos []string) (key [2]uint64) {
	for index, seed := range cacheSeeds {
		var hash maphash.Hash
		hash.SetSeed(seed)
		for _, items := range [][]string{images, videos} {
			maphash.WriteComparable(&hash, len(items))
			for _, item := range items {
				maphash.WriteComparable(&hash, len(item))
				maphash.WriteComparable(&hash, maphash.String(seed, item))
			}
		}
		key[index] = hash.Sum64()
	}
	return key
}

// WithDecisionMedia scopes attachments to the routing stage. Callers must not
// reuse this context for unrelated response-time or tool judgments.
func WithDecisionMedia(ctx context.Context, media map[string]DecisionMedia) context.Context {
	if len(media) == 0 {
		return ctx
	}
	copied := make(map[string]DecisionMedia, len(media))
	for name, value := range media {
		if value.identity == nil {
			value.Images, value.Videos = slices.Clone(value.Images), slices.Clone(value.Videos)
			value.identity = &mediaIdentity{images: value.Images, videos: value.Videos}
		}
		copied[name] = value
	}
	return context.WithValue(ctx, decisionMediaKey{}, copied)
}

func attachDecisionMedia(ctx context.Context, deployment string, request Request) Request {
	media, _ := ctx.Value(decisionMediaKey{}).(map[string]DecisionMedia)
	if selected, ok := media[deployment]; ok {
		request.Images, request.Videos = slices.Clone(selected.Images), slices.Clone(selected.Videos)
		request.media = selected.identity
	}
	return request
}

// ValidateDecisionMedia checks opt-in against the actual prepared runtime card.
func ValidateDecisionMedia(deployment config.ModelDeployment, card ModelCard) error {
	if err := deployment.ValidateDecisionMedia(); err != nil {
		return err
	}
	policy := deployment.Input.Media
	if policy == nil {
		return nil
	}
	if !card.Serves("decisions") {
		return fmt.Errorf("input.media requires the decisions surface")
	}
	for _, entry := range []struct {
		kind  string
		limit *config.DecisionMediaLimit
		bytes int
	}{
		{"image", policy.Images, card.ImageMaxBytes}, {"video", policy.Videos, card.VideoMaxBytes},
	} {
		if entry.limit == nil {
			continue
		}
		if !slices.Contains(card.Modalities, entry.kind) {
			return fmt.Errorf("input.media: model card does not support %s", entry.kind)
		}
		if entry.bytes <= 0 {
			return fmt.Errorf("input.media: model card has no %s byte limit", entry.kind)
		}
		if entry.limit.MaxBytes > entry.bytes {
			return fmt.Errorf("input.media: %s max_bytes exceeds model card limit %d", entry.kind, entry.bytes)
		}
	}
	return nil
}
