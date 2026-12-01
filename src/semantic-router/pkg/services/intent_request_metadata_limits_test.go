package services

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// Preview must accept exactly the metadata the live listener accepts, so a
// request that routes on a metadata rule can also be previewed.
func TestIntentRequestMetadataLimitsMatchLiveIngress(t *testing.T) {
	entries := func(n int) map[string]string {
		metadata := map[string]string{"cohort": "canary"}
		for i := len(metadata); i < n; i++ {
			metadata[fmt.Sprintf("k%d", i)] = "v"
		}
		return metadata
	}
	largeValues := func(n, size int) map[string]string {
		metadata := map[string]string{"cohort": "canary"}
		for i := 0; i < n; i++ {
			metadata[fmt.Sprintf("n%d", i)] = strings.Repeat("x", size)
		}
		return metadata
	}

	tests := []struct {
		name     string
		metadata map[string]string
		wantErr  bool
	}{
		{name: "33 entries", metadata: entries(33)},
		{name: "256 entries", metadata: entries(256)},
		{name: "257 entries", metadata: entries(257), wantErr: true},
		{name: "256-byte key", metadata: map[string]string{"cohort": "canary", strings.Repeat("k", 256): "v"}},
		{name: "257-byte key", metadata: map[string]string{"cohort": "canary", strings.Repeat("k", 257): "v"}, wantErr: true},
		{name: "8192-byte value", metadata: largeValues(1, 8192)},
		{name: "8193-byte value", metadata: largeValues(1, 8193), wantErr: true},
		{name: "total under 64 KiB", metadata: largeValues(8, 8000)},
		{name: "total over 64 KiB", metadata: largeValues(8, 8192), wantErr: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			input, err := (IntentRequest{Text: "hello", Metadata: test.metadata}).resolveSignalInput()
			if test.wantErr {
				require.ErrorIs(t, err, ErrInvalidRequestFacts)
				return
			}
			require.NoError(t, err)
			require.Equal(t, "canary", input.requestFacts.Metadata["cohort"])
		})
	}
}
