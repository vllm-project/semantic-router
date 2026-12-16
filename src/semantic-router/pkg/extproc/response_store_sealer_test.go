package extproc

import (
	"encoding/base64"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestResponseRecordSealerReadsItsKeysFromTheEnvironment(t *testing.T) {
	if sealer, err := responseRecordSealer(nil); sealer != nil || err != nil {
		t.Fatalf("encryption off = %v, %v", sealer, err)
	}
	key := base64.StdEncoding.EncodeToString([]byte(strings.Repeat("k", 32)))
	t.Setenv("RESPONSES_KEY", key)
	t.Setenv("RESPONSES_KEY_OLD", base64.StdEncoding.EncodeToString([]byte(strings.Repeat("o", 32))))
	t.Setenv("RESPONSES_KEY_SHORT", base64.StdEncoding.EncodeToString([]byte("short")))
	t.Setenv("RESPONSES_KEY_EMPTY", "")

	if sealer, err := responseRecordSealer(&config.ResponseAPIEncryptionConfig{KeyEnv: "RESPONSES_KEY", PreviousKeyEnv: "RESPONSES_KEY_OLD"}); sealer == nil || err != nil {
		t.Fatalf("both keys = %v, %v", sealer, err)
	}
	for _, e := range []config.ResponseAPIEncryptionConfig{
		{KeyEnv: "RESPONSES_KEY_UNSET"},
		{KeyEnv: "RESPONSES_KEY_EMPTY"},
		{KeyEnv: "RESPONSES_KEY_SHORT"},
		{KeyEnv: "RESPONSES_KEY", PreviousKeyEnv: "RESPONSES_KEY_UNSET"},
	} {
		sealer, err := responseRecordSealer(&e)
		if sealer != nil || err == nil {
			t.Fatalf("%+v = %v, %v; want the store to fail", e, sealer, err)
		}
		if strings.Contains(err.Error(), key) {
			t.Fatalf("the error names the key: %v", err)
		}
	}
}
