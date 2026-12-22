package retention

import (
	"context"
	"slices"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// RequestAdapter encodes a soft hint in a provider request. It receives an
// opaque session scoped to this target. Encoding alone cannot produce an ACK.
type RequestAdapter interface {
	Translator
	Encode(body []byte, session string, translation Translation) ([]byte, error)
}

// Binding pins a trusted deployment's backend independently of the adapter.
// Install one Adapter or RequestAdapter per target before serving requests.
type Binding struct {
	Backend string
	Version string
	Adapter Translator
}

// Dispatch negotiates on each attempt. No result from another backend or
// earlier attempt can authorize this one. Adapters must leave body immutable.
func (b Binding) Dispatch(ctx context.Context, directive *config.DecisionRetention, session string, body []byte) ([]byte, Outcome) {
	o := prepare(ctx, directive, b.Adapter, &b)
	if o.Status != StatusTranslated {
		return body, o
	}
	switch a := b.Adapter.(type) {
	case RequestAdapter:
		if session == "" {
			return body, o.stop(StatusUnsupported, "missing_session_scope")
		}
		encoded, err := a.Encode(body, session, *cloneTranslation(o.Translated))
		if ctx.Err() != nil {
			return body, o.stop(StatusFailed, "cancelled")
		}
		if err != nil || len(encoded) == 0 {
			return body, o.stop(StatusFailed, "hint_encoding_failed")
		}
		return encoded, o
	case Adapter:
		return body, confirm(ctx, o, a)
	default:
		return body, o.stop(StatusUnsupported, "unsupported_adapter")
	}
}

func (o Outcome) stop(status Status, reason string) Outcome {
	o.Status, o.Reason = status, reason
	return o
}

func prepare(ctx context.Context, directive *config.DecisionRetention, a Translator, pin *Binding) Outcome {
	o := Outcome{SchemaVersion: SchemaVersion, Requested: FromConfig(directive)}
	if directive == nil {
		return o.stop(StatusNotRequested, "")
	}
	if a == nil {
		return o.stop(StatusUnsupported, "no_retention_adapter")
	}
	if ctx.Err() != nil {
		return o.stop(StatusFailed, "cancelled")
	}
	cap := a.Capability()
	if !validCapability(cap) {
		return o.stop(StatusUnsupported, "invalid_capability")
	}
	cap.Features = slices.Clone(cap.Features)
	if pin != nil && (pin.Backend != cap.Backend || pin.Version != cap.Version) {
		return o.stop(StatusUnsupported, "backend_version_mismatch")
	}
	if len(cap.Features) == 0 {
		return o.stop(StatusUnsupported, "no_supported_retention_feature")
	}
	tr := a.Translate(*cloneDirective(o.Requested))
	if ctx.Err() != nil {
		return o.stop(StatusFailed, "cancelled")
	}
	if tr.Status == StatusUnsupported {
		o.Translated = &Translation{Capability: cap, Status: StatusUnsupported, Reason: "no_supported_retention_feature"}
		return o.stop(StatusUnsupported, o.Translated.Reason)
	}
	if tr.Status != StatusTranslated || !sameCapability(cap, tr.Capability) || !validActions(cap, o.Requested, tr.Actions) {
		return o.stop(StatusFailed, "invalid_translation")
	}
	// Persist only bounded facts. Provider text can contain identifiers.
	tr.Reason = ""
	o.Translated = cloneTranslation(&tr)
	o.Status = StatusTranslated
	return o
}

func confirm(ctx context.Context, o Outcome, a Adapter) Outcome {
	ack, err := a.Acknowledge(ctx, *cloneTranslation(o.Translated))
	if ctx.Err() != nil {
		return o.stop(StatusFailed, "cancelled")
	}
	if err != nil {
		return o.stop(StatusFailed, "acknowledgement_failed")
	}
	if ack.Status != StatusAcknowledged || !sameCapability(o.Translated.Capability, ack.Capability) || !slices.Equal(ack.Actions, o.Translated.Actions) {
		return o.stop(StatusFailed, "invalid_acknowledgement")
	}
	ack.Reason = ""
	o.Acknowledged = cloneAcknowledgement(&ack)
	obs, err := a.Observe(ctx, ack)
	if ctx.Err() != nil || err != nil {
		return o.stop(StatusAcknowledged, "observation_unavailable")
	}
	if obs.Status != StatusObserved {
		return o.stop(StatusFailed, "invalid_observation")
	}
	// Only lifecycle vocabulary may cross the Replay boundary.
	switch obs.Reason {
	case "expired", "evicted", "retained", "not_retained", "backend_restarted":
	default:
		obs.Reason = ""
	}
	o.Observed = &obs
	return o.stop(StatusObserved, "")
}

func sameCapability(a, b Capability) bool {
	return a.Backend == b.Backend && a.Version == b.Version && slices.Equal(a.Features, b.Features)
}

func validCapability(c Capability) bool {
	if strings.TrimSpace(c.Backend) == "" || len(c.Backend) > 64 || strings.TrimSpace(c.Version) == "" ||
		len(c.Version) > 128 || len(c.Features) > 4 {
		return false
	}
	for i, f := range c.Features {
		switch f {
		case FeatureDrop, FeatureTTLTurns, FeatureKeepCurrentModel, FeaturePreferPrefixRetention:
		default:
			return false
		}
		if slices.Contains(c.Features[:i], f) {
			return false
		}
	}
	return true
}

// Actions may cover a subset of a directive, never invent a stronger one.
func validActions(c Capability, d *Directive, actions []Action) bool {
	if len(actions) == 0 || len(actions) > len(c.Features) {
		return false
	}
	for i, a := range actions {
		if !c.Supports(a.Feature) || slices.Contains(actions[:i], a) {
			return false
		}
		var value *bool
		switch a.Feature {
		case FeatureDrop:
			value = d.Drop
		case FeatureKeepCurrentModel:
			value = d.KeepCurrentModel
		case FeaturePreferPrefixRetention:
			value = d.PreferPrefixRetention
		case FeatureTTLTurns:
			if d.TTLTurns == nil || a.Value != strconv.Itoa(*d.TTLTurns) {
				return false
			}
			continue
		}
		if value == nil || a.Value != strconv.FormatBool(*value) {
			return false
		}
	}
	return true
}
