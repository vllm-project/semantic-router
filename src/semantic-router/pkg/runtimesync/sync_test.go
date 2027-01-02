package runtimesync

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestPythonScript(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is required to exercise the sync script")
	}
	root := filepath.Join(t.TempDir(), "CLI's directory")
	module := filepath.Join(root, "cli", "commands")
	if err := os.MkdirAll(module, 0o700); err != nil {
		t.Fatal(err)
	}
	const stub = `def sync_runtime_config(config_path, *, algorithm):
    print(repr(algorithm))
    return config_path
`
	if err := os.WriteFile(filepath.Join(module, "runtime_support.py"), []byte(stub), 0o600); err != nil {
		t.Fatal(err)
	}

	const path = `user's "active" config.yaml`
	for _, tc := range []struct{ override, want string }{
		{"", "None"},
		{"   ", "None"},
		{"  static  ", "'static'"},
	} {
		t.Setenv("VLLM_SR_ALGORITHM_OVERRIDE", tc.override)
		out, err := exec.Command(python, "-IS", "-c", PythonScript(root, path)).CombinedOutput()
		if err != nil {
			t.Fatalf("sync script failed: %v\n%s", err, out)
		}
		if want := tc.want + "\n" + path + "\n"; string(out) != want {
			t.Errorf("override %q: got %q, want %q", tc.override, out, want)
		}
	}
}

func TestParseOutput(t *testing.T) {
	for _, tc := range []struct{ output, want string }{
		{"", "fallback.yaml"},
		{" \t\n", "fallback.yaml"},
		{"active.yaml", "active.yaml"},
		{"starting\nupdated\r\n  runtime config.yaml \r\n\n", "runtime config.yaml"},
	} {
		if got := ParseOutput(tc.output, "fallback.yaml"); got != tc.want {
			t.Errorf("ParseOutput(%q) = %q, want %q", tc.output, got, tc.want)
		}
	}
}
