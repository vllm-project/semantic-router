package config

import (
	"os"
	"path/filepath"
)

// WriteFileAtomically replaces the file at path with data through a temporary
// file at path+".tmp": it keeps the replaced file's mode (KeepReplacedFileMode),
// writes and syncs the temporary file, closes it, renames it over path with
// rename, and then makes a best-effort sync of the parent directory so the
// rename is durable too.
//
// A failure at any step removes the temporary file and returns that step's
// error unchanged. A failed rename leaves the previous file intact: it never
// falls back to writing path directly. rename is the caller's, usually
// os.Rename, so a caller's tests can inject a rename failure.
func WriteFileAtomically(path string, data []byte, rename func(oldpath, newpath string) error) error {
	tmpPath := path + ".tmp"
	tmpFile, err := os.OpenFile(tmpPath, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		return err
	}
	err = KeepReplacedFileMode(tmpFile, path)
	if err == nil {
		_, err = tmpFile.Write(data)
	}
	if err == nil {
		err = tmpFile.Sync()
	}
	if err != nil {
		_ = tmpFile.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := tmpFile.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if err := rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	if dir, err := os.Open(filepath.Dir(path)); err == nil {
		_ = dir.Sync()
		_ = dir.Close()
	}
	return nil
}
