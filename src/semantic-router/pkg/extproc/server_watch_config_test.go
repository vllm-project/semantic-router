package extproc

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"go.uber.org/zap"
	"go.uber.org/zap/zaptest/observer"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
)

func TestShouldReloadForConfigEvent(t *testing.T) {
	cfgDir := "/app/config"
	cfgFile := filepath.Join(cfgDir, "config.yaml")

	tests := []struct {
		name      string
		eventPath string
		want      bool
	}{
		{
			name:      "exact config file path",
			eventPath: cfgFile,
			want:      true,
		},
		{
			name:      "config basename in watched dir",
			eventPath: filepath.Join(cfgDir, "config.yaml"),
			want:      true,
		},
		{
			name:      "configmap data symlink swap",
			eventPath: filepath.Join(cfgDir, "..data_tmp"),
			want:      true,
		},
		{
			name:      "startup status writability probe",
			eventPath: filepath.Join(cfgDir, ".vllm-sr-write-check-123"),
			want:      false,
		},
		{
			name:      "unrelated sibling file",
			eventPath: filepath.Join(cfgDir, "router-runtime.json"),
			want:      false,
		},
		{
			name:      "event in other directory",
			eventPath: "/tmp/config.yaml",
			want:      false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := shouldReloadForConfigEvent(cfgFile, cfgDir, tc.eventPath)
			if got != tc.want {
				t.Fatalf("shouldReloadForConfigEvent(%q) = %t, want %t", tc.eventPath, got, tc.want)
			}
		})
	}
}

// A configuration written the moment the server reports serving is reloaded
// in both gateway modes.
func TestConfigWrittenAsTheServerReportsServingIsReloaded(t *testing.T) {
	starts := map[string]func(*Server, context.Context, func()) error{
		"standalone": (*Server).StartContextWithoutExtProc,
		"extproc":    (*Server).StartContextWithReady,
	}
	for name, start := range starts {
		t.Run(name, func(t *testing.T) {
			defer stubReloadSeams(t)()
			configPath := filepath.Join(t.TempDir(), "config.yaml")
			if err := os.WriteFile(configPath, []byte("version: v0.5\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			reloaded := make(chan struct{}, 1)
			// The fsnotify watch parses the file by path. A path under a
			// symlinked directory, such as macOS's /var, is polled, and the
			// poll parses the bytes it read.
			parseReloadConfigBytes = func([]byte, string) (*config.RouterConfig, error) {
				select {
				case reloaded <- struct{}{}:
				default:
				}
				return nil, errors.New("the reload began")
			}
			parseReloadConfig = func(path string) (*config.RouterConfig, error) { return parseReloadConfigBytes(nil, path) }
			initial := &config.RouterConfig{}
			server := &Server{configPath: configPath, service: NewRouterService(&OpenAIRouter{Config: initial}), runtime: routerruntime.NewRegistry(initial)}

			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan error, 1)
			go func() {
				done <- start(server, ctx, func() {
					if err := os.WriteFile(configPath, []byte("version: v0.5\n# edited\n"), 0o600); err != nil {
						t.Error(err)
					}
				})
			}()
			select {
			case <-reloaded:
			case <-time.After(10 * time.Second):
				t.Error("the configuration written as the server reported serving was never reloaded")
			}
			cancel()
			if err := <-done; err != nil {
				t.Fatal(err)
			}
			if err := server.lifecycle.stopAndWaitForBackgroundWork(context.Background()); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestConfigWatchFollowsSymlinkUpdates(t *testing.T) {
	for _, layout := range []string{"target file", "ancestor link", "dangling link", "link added after startup", "kubelet ConfigMap volume"} {
		t.Run(layout, func(t *testing.T) {
			core, events := observer.New(zap.InfoLevel)
			t.Cleanup(zap.ReplaceGlobals(zap.New(core)))
			server, _, _ := newLifecycleTestServer(t)
			stubPassingReload(t)
			runtimeDir, managedDir := t.TempDir(), t.TempDir()
			configPath := filepath.Join(runtimeDir, "config.yaml")
			target := filepath.Join(managedDir, "config.yaml")
			advance := func(revision string) {
				writeWatchedConfig(t, target, revision)
			}
			advance("A")
			switch layout {
			case "target file":
				makeConfigSymlink(t, target, configPath)
			case "dangling link":
				makeConfigSymlink(t, target, configPath)
				if err := os.Remove(target); err != nil {
					t.Fatal(err)
				}
			case "ancestor link":
				link := filepath.Join(runtimeDir, "current")
				configPath = filepath.Join(link, "config.yaml")
				makeConfigSymlink(t, managedDir, link)
				advance = func(revision string) {
					nextDir := t.TempDir()
					writeWatchedConfig(t, filepath.Join(nextDir, "config.yaml"), revision)
					replaceConfigSymlink(t, nextDir, link)
				}
			case "link added after startup":
				writeWatchedConfig(t, configPath, "A")
			case "kubelet ConfigMap volume":
				// kubelet's projection of a ConfigMap directory (configMap.liveReload):
				// config.yaml -> ..data/config.yaml, ..data -> ..<timestamp>, and an
				// update writes a new timestamped directory and swaps ..data.
				revision := 0
				projectRevision := func(contents string) {
					revision++
					dir := filepath.Join(runtimeDir, fmt.Sprintf("..2026_12_10_%02d", revision))
					if err := os.Mkdir(dir, 0o755); err != nil {
						t.Fatal(err)
					}
					writeWatchedConfig(t, filepath.Join(dir, "config.yaml"), contents)
					data := filepath.Join(runtimeDir, "..data")
					if revision == 1 {
						makeConfigSymlink(t, filepath.Base(dir), data)
						return
					}
					replaceConfigSymlink(t, filepath.Base(dir), data)
				}
				projectRevision("A")
				makeConfigSymlink(t, filepath.Join("..data", "config.yaml"), configPath)
				advance = projectRevision
			}

			parseReloadConfigBytes = func(contents []byte, _ string) (*config.RouterConfig, error) {
				return &config.RouterConfig{DocumentHash: documentDigest(contents)}, nil
			}
			parseReloadConfig = func(path string) (*config.RouterConfig, error) {
				contents, err := os.ReadFile(path)
				if err != nil {
					return nil, err
				}
				return parseReloadConfigBytes(contents, path)
			}
			server.configPath = configPath
			watch := server.prepareConfigWatch()
			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan struct{})
			go func() {
				defer close(done)
				watch(ctx)
			}()
			defer func() {
				cancel()
				<-done
				if err := server.lifecycle.stopAndWaitForBackgroundWork(context.Background()); err != nil {
					t.Error(err)
				}
			}()

			advance("B")
			if layout == "link added after startup" {
				replaceConfigSymlink(t, target, configPath)
			}
			waitForWatchedConfig(t, server, "B")
			pollStarts := events.FilterMessage(configWatcherPollingLink).All()
			if len(pollStarts) != 1 {
				t.Fatalf("got %d symlink poll starts, want one", len(pollStarts))
			}
			if got := pollStarts[0].ContextMap()["interval_ms"]; got != int64(3000) {
				t.Errorf("symlink poll interval = %v ms, want 3000 ms", got)
			}
			advance("C")
			waitForWatchedConfig(t, server, "C")
		})
	}
}

func writeWatchedConfig(t *testing.T, path, revision string) {
	t.Helper()
	replacement := path + ".tmp"
	if err := os.WriteFile(replacement, []byte(revision), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, path); err != nil {
		t.Fatal(err)
	}
}

func TestPolledConfigDoesNotActivateSupersededTarget(t *testing.T) {
	server, _, path := newLifecycleTestServer(t)
	stubPassingReload(t)
	first := filepath.Join(t.TempDir(), "config.yaml")
	second := filepath.Join(t.TempDir(), "config.yaml")
	writeWatchedConfig(t, first, "candidate")
	writeWatchedConfig(t, second, "candidate")
	replaceConfigSymlink(t, first, path)
	revision, err := readConfigFileRevision(path)
	if err != nil {
		t.Fatal(err)
	}
	// Management-attributed file updates must still verify the file at publication.
	server.configManager().Attribute(revision.digest(), configsnapshot.Origin{Source: configsnapshot.SourceAPI})
	parseReloadConfigBytes = func(contents []byte, resolvedPath string) (*config.RouterConfig, error) {
		if resolvedPath != revision.path || string(contents) != "candidate" {
			t.Fatalf("parsed %q from %q, want the sampled revision", contents, resolvedPath)
		}
		replaceConfigSymlink(t, second, path)
		return &config.RouterConfig{DocumentHash: documentDigest(contents)}, nil
	}
	if err := server.reloadRouterFromFileRevision(path, &revision); !errors.Is(err, errConfigReloadSuperseded) {
		t.Fatalf("reload superseded target: got %v, want %v", err, errConfigReloadSuperseded)
	}
	if got := string(server.service.Snapshot().Document()); got != "startup" {
		t.Fatalf("active document = %q, want startup", got)
	}
}

func makeConfigSymlink(t *testing.T, target, path string) {
	t.Helper()
	if err := os.Symlink(target, path); err != nil {
		if errors.Is(err, os.ErrPermission) {
			t.Skipf("cannot create symlinks: %v", err)
		}
		t.Fatal(err)
	}
}

func replaceConfigSymlink(t *testing.T, target, path string) {
	t.Helper()
	replacement := path + ".tmp"
	makeConfigSymlink(t, target, replacement)
	if err := os.Rename(replacement, path); err != nil {
		t.Fatal(err)
	}
}

func waitForWatchedConfig(t *testing.T, server *Server, want string) {
	t.Helper()
	timeout := time.NewTimer(5 * time.Second)
	defer timeout.Stop()
	ticks := time.NewTicker(10 * time.Millisecond)
	defer ticks.Stop()
	for {
		select {
		case <-ticks.C:
			if snapshot := server.service.Snapshot(); string(snapshot.Document()) == want {
				return
			}
		case <-timeout.C:
			t.Fatalf("config revision %s did not reload", want)
		}
	}
}
