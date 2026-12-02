package extproc

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPollConfigFileChangesAcrossAtomicReplacement(t *testing.T) {
	path := filepath.Join(t.TempDir(), "router.yaml")
	if err := os.WriteFile(path, []byte("before"), 0o600); err != nil {
		t.Fatal(err)
	}

	ticks := make(chan time.Time)
	changes := make(chan struct{}, 2)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		pollConfigFileChanges(ctx, path, newConfigFileBaseline(path), ticks, func(configFileRevision) bool {
			changes <- struct{}{}
			return true
		})
	}()
	defer func() {
		cancel()
		<-done
	}()

	ticks <- time.Now()
	if err := os.WriteFile(path, []byte("after!"), 0o600); err != nil {
		t.Fatal(err)
	}
	ticks <- time.Now()
	waitForPolledConfigChange(t, changes)

	replacement := filepath.Join(filepath.Dir(path), "router.yaml.tmp")
	if err := os.WriteFile(replacement, []byte("newest"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, path); err != nil {
		t.Fatal(err)
	}
	ticks <- time.Now()
	waitForPolledConfigChange(t, changes)
}

func TestPollConfigFileChangesWhenSourceAppears(t *testing.T) {
	path := filepath.Join(t.TempDir(), "router.yaml")
	ticks := make(chan time.Time)
	changes := make(chan struct{}, 1)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		pollConfigFileChanges(ctx, path, newConfigFileBaseline(path), ticks, func(configFileRevision) bool {
			changes <- struct{}{}
			return true
		})
	}()
	defer func() {
		cancel()
		<-done
	}()

	ticks <- time.Now()
	if err := os.WriteFile(path, []byte("created"), 0o600); err != nil {
		t.Fatal(err)
	}
	ticks <- time.Now()
	waitForPolledConfigChange(t, changes)
}

func TestPollConfigFileChangesSinceItsBaseline(t *testing.T) {
	path := filepath.Join(t.TempDir(), "router.yaml")
	if err := os.WriteFile(path, []byte("before"), 0o600); err != nil {
		t.Fatal(err)
	}
	baseline := newConfigFileBaseline(path)
	if err := os.WriteFile(path, []byte("written before polling began"), 0o600); err != nil {
		t.Fatal(err)
	}

	ticks := make(chan time.Time)
	changes := make(chan struct{}, 1)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		pollConfigFileChanges(ctx, path, baseline, ticks, func(configFileRevision) bool {
			changes <- struct{}{}
			return true
		})
	}()
	defer func() {
		cancel()
		<-done
	}()

	ticks <- time.Now()
	waitForPolledConfigChange(t, changes)
}

func TestPollConfigFileChangesRetriesSupersededTarget(t *testing.T) {
	dir := t.TempDir()
	first, second := filepath.Join(dir, "first.yaml"), filepath.Join(dir, "second.yaml")
	writeWatchedConfig(t, first, "identical")
	writeWatchedConfig(t, second, "identical")
	path := filepath.Join(dir, "router.yaml")
	makeConfigSymlink(t, first, path)
	baseline := newConfigFileBaseline(path)
	replaceConfigSymlink(t, second, path)

	ticks := make(chan time.Time, 2)
	attempted := make(chan configFileRevision, 2)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		attempts := 0
		pollConfigFileChanges(ctx, path, baseline, ticks, func(revision configFileRevision) bool {
			attempts++
			attempted <- revision
			return attempts > 1
		})
	}()
	defer func() {
		cancel()
		<-done
	}()

	for range 2 {
		ticks <- time.Now()
		select {
		case revision := <-attempted:
			if revision.path == baseline.revision.path || revision.hash != baseline.revision.hash {
				t.Fatalf("got %+v, want a different target with the same bytes as %+v", revision, baseline.revision)
			}
		case <-time.After(time.Second):
			t.Fatal("the replacement target was not attempted")
		}
	}
}

func waitForPolledConfigChange(t *testing.T, changes <-chan struct{}) {
	t.Helper()
	select {
	case <-changes:
	case <-time.After(time.Second):
		t.Fatal("config file change was not detected")
	}
}
