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
