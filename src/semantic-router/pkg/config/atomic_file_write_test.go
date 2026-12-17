package config

import (
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestWriteFileAtomicallyWritesTheBytesAndLeavesNoTemporaryFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte("routing: {old: true}\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := WriteFileAtomically(path, []byte("routing: {new: true}\n"), os.Rename); err != nil {
		t.Fatalf("WriteFileAtomically: %v", err)
	}

	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "routing: {new: true}\n" {
		t.Fatalf("file content = %q, want %q", got, "routing: {new: true}\n")
	}
	if _, err := os.Stat(path + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("temporary file remains after a successful write, stat err = %v", err)
	}
}

func TestWriteFileAtomicallyCreatesAMissingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")

	if err := WriteFileAtomically(path, []byte("routing: {}\n"), os.Rename); err != nil {
		t.Fatalf("WriteFileAtomically: %v", err)
	}

	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(got) != "routing: {}\n" {
		t.Fatalf("file content = %q, want %q", got, "routing: {}\n")
	}
}

func TestWriteFileAtomicallyKeepsTheReplacedFileMode(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("Windows has no POSIX file modes")
	}
	path := filepath.Join(t.TempDir(), "config.yaml")
	for _, mode := range []os.FileMode{0o600, 0o640, 0o644} {
		if err := os.WriteFile(path, []byte("routing: {}\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(path, mode); err != nil {
			t.Fatal(err)
		}
		if err := WriteFileAtomically(path, []byte("routing: {new: true}\n"), os.Rename); err != nil {
			t.Fatalf("WriteFileAtomically: %v", err)
		}
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		if info.Mode().Perm() != mode {
			t.Fatalf("file mode = %o after a write, want %o", info.Mode().Perm(), mode)
		}
	}
}

// A failed rename returns its own error, keeps the previous bytes and removes
// the temporary file; it never falls back to writing the file directly.
func TestWriteFileAtomicallyRenameFailureKeepsThePreviousFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.yaml")
	original := []byte("routing: {original: true}\n")
	if err := os.WriteFile(path, original, 0o644); err != nil {
		t.Fatal(err)
	}
	renameErr := errors.New("simulated rename failure: device or resource busy")

	err := WriteFileAtomically(path, []byte("routing: {new: true}\n"), func(string, string) error { return renameErr })
	if !errors.Is(err, renameErr) {
		t.Fatalf("WriteFileAtomically error = %v, want %v", err, renameErr)
	}

	got, readErr := os.ReadFile(path)
	if readErr != nil {
		t.Fatal(readErr)
	}
	if string(got) != string(original) {
		t.Fatalf("file changed after a failed rename: got %q, want %q", got, original)
	}
	if _, statErr := os.Stat(path + ".tmp"); !os.IsNotExist(statErr) {
		t.Fatalf("temporary file remains after a failed rename, stat err = %v", statErr)
	}
}

func TestWriteFileAtomicallyTemporaryFileOpenFailureDoesNotRename(t *testing.T) {
	dir := t.TempDir()
	// A regular file as the parent makes opening "<path>.tmp" fail.
	notADir := filepath.Join(dir, "not-a-dir")
	if err := os.WriteFile(notADir, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(notADir, "config.yaml")
	renamed := false

	err := WriteFileAtomically(path, []byte("routing: {}\n"), func(string, string) error {
		renamed = true
		return nil
	})
	if err == nil {
		t.Fatal("WriteFileAtomically succeeded with an unopenable temporary file")
	}
	if renamed {
		t.Fatal("WriteFileAtomically renamed after failing to open the temporary file")
	}
}
