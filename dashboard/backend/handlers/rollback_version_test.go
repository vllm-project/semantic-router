package handlers

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The rollback handler reads <configDir>/.vllm-sr/config-backups/config.<version>.yaml
// for the version the request names. A version that carries path separators
// walks out of the backup directory, so the request opens a file no backup ever
// wrote. Only a version naming a stored backup may be read.
func TestFindRollbackVersionCannotEscapeBackupDir(t *testing.T) {
	root := t.TempDir()
	configDir := filepath.Join(root, "config")
	planted := filepath.Join(root, "planted.yaml")
	if err := os.WriteFile(planted, []byte("{{{ not a config\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	handler := RollbackHandler(filepath.Join(configDir, "config.yaml"), false, configDir)
	recorder := httptest.NewRecorder()
	request := httptest.NewRequest(http.MethodPost, "/api/router/config/rollback", strings.NewReader(`{"version":"a/../../../../planted"}`))
	handler(recorder, request)

	// 404 version_not_found is the correct answer: no backup has that version.
	// Any other status means the handler opened the planted file outside the
	// backup directory (400 backup_invalid is its YAML parse failing on it).
	if recorder.Code != http.StatusNotFound {
		t.Fatalf("status = %d body = %s, want %d version_not_found; the version was resolved outside the backup directory",
			recorder.Code, strings.TrimSpace(recorder.Body.String()), http.StatusNotFound)
	}
}

func TestReadConfigBackupAcceptsStoredBareName(t *testing.T) {
	configDir := t.TempDir()
	if err := os.MkdirAll(configBackupDir(configDir), 0o700); err != nil {
		t.Fatal(err)
	}
	for _, version := range []string{"20261224-123456", "legacy..version"} {
		t.Run(version, func(t *testing.T) {
			want := "stored backup " + version
			if err := os.WriteFile(filepath.Join(configBackupDir(configDir), "config."+version+".yaml"), []byte(want), 0o600); err != nil {
				t.Fatal(err)
			}
			got, err := readConfigBackup(configDir, version)
			if err != nil || string(got) != want {
				t.Fatalf("readConfigBackup(%q) = %q, %v; want %q", version, got, err, want)
			}
		})
	}
}
