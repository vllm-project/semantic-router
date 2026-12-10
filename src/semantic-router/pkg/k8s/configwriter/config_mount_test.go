package configwriter

import (
	"os"
	"path/filepath"
	"testing"
)

func TestConfigMountRefreshes(t *testing.T) {
	dir := t.TempDir()
	plain := filepath.Join(dir, "plain.yaml")
	if err := os.WriteFile(plain, []byte("a: 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// A subPath mount: a plain file.
	if ConfigMountRefreshes(plain) {
		t.Fatal("a plain file was reported as a refreshing ConfigMap volume")
	}

	// A ConfigMap volume: config.yaml -> ..data/config.yaml, ..data -> ..<timestamp>.
	revision := filepath.Join(dir, "..2026_12_10")
	if err := os.Mkdir(revision, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(revision, "config.yaml"), []byte("a: 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Base(revision), filepath.Join(dir, "..data")); err != nil {
		t.Fatal(err)
	}
	projected := filepath.Join(dir, "config.yaml")
	if err := os.Symlink(filepath.Join("..data", "config.yaml"), projected); err != nil {
		t.Fatal(err)
	}
	if !ConfigMountRefreshes(projected) {
		t.Fatal("a kubelet-projected ConfigMap file was not reported as refreshing")
	}

	// A symlink that is not a ConfigMap projection (no ..data beside it).
	other := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.Symlink(plain, other); err != nil {
		t.Fatal(err)
	}
	if ConfigMountRefreshes(other) {
		t.Fatal("a plain symlink was reported as a refreshing ConfigMap volume")
	}
}
