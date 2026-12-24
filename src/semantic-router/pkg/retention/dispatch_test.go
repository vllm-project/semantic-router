package retention

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

type lifecycleAdapter struct {
	fakeAdapter
	translate func(*Translation)
	ack       func(*Acknowledgement)
	observed  bool
}

func (a *lifecycleAdapter) Translate(d Directive) Translation {
	t := a.fakeAdapter.Translate(d)
	if a.translate != nil {
		a.translate(&t)
	}
	return t
}

func (a *lifecycleAdapter) Acknowledge(ctx context.Context, t Translation) (Acknowledgement, error) {
	ack, err := a.fakeAdapter.Acknowledge(ctx, t)
	if a.ack != nil {
		a.ack(&ack)
	}
	return ack, err
}

func (a *lifecycleAdapter) Observe(ctx context.Context, ack Acknowledgement) (Observation, error) {
	a.observed = true
	return a.fakeAdapter.Observe(ctx, ack)
}

func TestRetentionDispatchNegotiatesEachAttempt(t *testing.T) {
	turns := 2
	d := &config.DecisionRetention{TTLTurns: &turns}
	a := &lifecycleAdapter{fakeAdapter: fakeAdapter{capability: Capability{Backend: "pool", Version: "v1", Features: []Feature{FeatureTTLTurns}}}}
	b := Binding{Backend: "pool", Version: "v1", Adapter: a}
	run := func(ctx context.Context) Outcome {
		body, o := b.Dispatch(ctx, d, "session", []byte("original"))
		require.Equal(t, "original", string(body))
		return o
	}
	first := run(t.Context())
	require.Equal(t, StatusObserved, first.Status)
	a.capability.Version = "v2"
	a.observed = false
	retry := run(t.Context())
	require.Equal(t, "backend_version_mismatch", retry.Reason)
	require.Nil(t, retry.Acknowledged)
	require.False(t, a.observed)
	b.Version = "v2"
	a.observeErr = errors.New("backend restarted")
	restart := run(t.Context())
	require.Equal(t, StatusAcknowledged, restart.Status)
	require.Nil(t, restart.Observed)
	require.Equal(t, "v1", first.Translated.Capability.Version)
	a.observed = false
	ctx, cancel := context.WithCancel(t.Context())
	a.ack = func(*Acknowledgement) { cancel() }
	require.Equal(t, "cancelled", run(ctx).Reason)
	require.False(t, a.observed)
	require.Equal(t, "cancelled", run(ctx).Reason)
}

func TestRetentionRejectsInconsistentAdapterReceipts(t *testing.T) {
	flag := true
	d := &config.DecisionRetention{PreferPrefixRetention: &flag}
	for _, tc := range []struct {
		name      string
		translate func(*Translation)
		ack       func(*Acknowledgement)
	}{
		{"unadvertised", func(tr *Translation) { tr.Actions[0].Feature = FeatureDrop }, nil},
		{"different directive", func(tr *Translation) { tr.Actions[0].Value = "false" }, nil},
		{"wrong translation version", func(tr *Translation) { tr.Capability.Version = "v2" }, nil},
		{"wrong acknowledgement version", nil, func(ack *Acknowledgement) { ack.Capability.Version = "v2" }},
		{"missing action", nil, func(ack *Acknowledgement) { ack.Actions = nil }},
		{"wrong action", nil, func(ack *Acknowledgement) { ack.Actions[0].Value = "false" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			a := &lifecycleAdapter{fakeAdapter: fakeAdapter{capability: Capability{Backend: "pool", Version: "v1", Features: []Feature{FeaturePreferPrefixRetention}}}, translate: tc.translate, ack: tc.ack}
			o := Resolve(t.Context(), d, a)
			require.Equal(t, StatusFailed, o.Status)
			require.Nil(t, o.Acknowledged)
			require.False(t, a.observed)
			if tc.ack != nil {
				require.Equal(t, "true", o.Translated.Actions[0].Value)
			}
		})
	}
}
