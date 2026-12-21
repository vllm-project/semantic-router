package extproc

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/fsnotify/fsnotify"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

const (
	configReloadDebounceWindow      = 250 * time.Millisecond
	configReloadSettleDelay         = 300 * time.Millisecond
	configReloadPollInterval        = time.Second
	configReloadSymlinkPollInterval = 3 * time.Second
	configWatcherPollingLink        = "config_watcher_polling_symlink"
)

type configFileReloadLoop struct {
	server  *Server
	watcher *fsnotify.Watcher
	cfgFile string
	cfgDir  string
	pending bool
	last    time.Time
}

// prepareConfigWatch starts observing the active config source and returns
// the loop that reloads the router on its changes. The server calls it before
// it reports serving: a change written as soon as the server is ready must
// find the watch in place.
func (s *Server) prepareConfigWatch() func(context.Context) {
	if s.usesKubernetesConfigSource() {
		// The controller calls ActivateKubernetesConfig directly and waits for
		// acknowledgement. A best-effort broadcast cannot establish readiness.
		return func(ctx context.Context) { <-ctx.Done() }
	}

	// A watch on a symlink's target can disappear when the target is replaced.
	// Poll the configured path so both file and directory links are resolved again.
	if configPathUsesSymlink(s.configPath) {
		return s.prepareFileConfigPoll(configWatcherPollingLink, configReloadSymlinkPollInterval)
	}
	watcher, cfgDir, ok := newConfigFileWatcher(s.configPath)
	if !ok {
		return s.prepareFileConfigPoll("config_watcher_polling_fallback", configReloadPollInterval)
	}
	loop := configFileReloadLoop{
		server:  s,
		watcher: watcher,
		cfgFile: s.configPath,
		cfgDir:  cfgDir,
	}
	return func(ctx context.Context) {
		followLink := loop.run(ctx)
		_ = watcher.Close()
		if followLink {
			loop.poll(ctx, configFileBaseline{}, configWatcherPollingLink, configReloadSymlinkPollInterval)
		}
	}
}

func configPathUsesSymlink(path string) bool {
	absolute, err := filepath.Abs(path)
	if err != nil {
		return false
	}
	for path := absolute; ; path = filepath.Dir(path) {
		// Lstat recognizes a link even while its target is unavailable.
		if info, err := os.Lstat(path); err == nil && info.Mode()&os.ModeSymlink != 0 {
			return true
		}
		if filepath.Dir(path) == path {
			return false
		}
	}
}

func (s *Server) prepareFileConfigPoll(event string, interval time.Duration) func(context.Context) {
	baseline := newConfigFileBaseline(s.configPath)
	if cfg := s.CurrentConfig(); baseline.ok && cfg != nil && cfg.DocumentHash != "" {
		// The active configuration was loaded before the watcher was prepared.
		if cfg.DocumentHash != baseline.revision.digest() ||
			(cfg.ConfigBaseDir != "" && strings.TrimSpace(os.Getenv(config.ConfigBaseDirEnv)) == "" && cfg.ConfigBaseDir != filepath.Dir(baseline.revision.path)) {
			baseline.ok = false
		}
	}
	return func(ctx context.Context) {
		loop := configFileReloadLoop{server: s, cfgFile: s.configPath}
		loop.poll(ctx, baseline, event, interval)
	}
}

func (l *configFileReloadLoop) poll(ctx context.Context, baseline configFileBaseline, event string, interval time.Duration) {
	logging.ComponentEvent("extproc", event, map[string]interface{}{
		"file":        l.cfgFile,
		"interval_ms": int(interval / time.Millisecond),
	})
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	pollConfigFileChanges(ctx, l.cfgFile, baseline, ticker.C, func(revision configFileRevision) bool {
		finish, ok := l.server.lifecycle.startReload()
		if !ok {
			return false
		}
		done := make(chan struct{})
		attempted := false
		goSafely("config_reload_poller", func() {
			defer close(done)
			defer finish()
			err := l.reloadAfterSettle(ctx, &revision)
			attempted = !errors.Is(err, errConfigReloadSuperseded)
		})
		<-done
		return attempted
	})
}

// configFileBaseline identifies the previous target and content;
// ok is false when the file could not be read then.
type configFileBaseline struct {
	revision configFileRevision
	ok       bool
}

type configFileRevision struct {
	path string
	hash [sha256.Size]byte
}

func (r configFileRevision) digest() string {
	return hex.EncodeToString(r.hash[:])
}

func (r configFileRevision) verify(path string) error {
	current, err := readConfigFileRevision(path)
	if err != nil || current != r {
		return errConfigReloadSuperseded
	}
	return nil
}

func newConfigFileBaseline(cfgFile string) configFileBaseline {
	revision, err := readConfigFileRevision(cfgFile)
	return configFileBaseline{revision: revision, ok: err == nil}
}

func pollConfigFileChanges(ctx context.Context, cfgFile string, baseline configFileBaseline, ticks <-chan time.Time, onChange func(configFileRevision) bool) {
	previous, haveBaseline := baseline.revision, baseline.ok
	for {
		select {
		case <-ctx.Done():
			return
		case _, ok := <-ticks:
			if !ok {
				return
			}
			current, readErr := readConfigFileRevision(cfgFile)
			if readErr != nil {
				continue
			}
			// Keep the previous baseline if the file changed during the reload.
			if (!haveBaseline || current != previous) && onChange(current) {
				previous = current
				haveBaseline = true
			}
		}
	}
}

func readConfigFileRevision(path string) (configFileRevision, error) {
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return configFileRevision{}, err
	}
	data, err := os.ReadFile(resolved)
	if err != nil {
		return configFileRevision{}, err
	}
	return configFileRevision{path: resolved, hash: sha256.Sum256(data)}, nil
}

func newConfigFileWatcher(cfgFile string) (*fsnotify.Watcher, string, bool) {
	watcher, err := fsnotify.NewWatcher()
	if err != nil {
		logging.ComponentErrorEvent("extproc", "config_watcher_error", map[string]interface{}{
			"stage": "create_watcher",
			"error": err.Error(),
		})
		return nil, "", false
	}

	cfgDir := filepath.Dir(cfgFile)
	if err := watcher.Add(cfgDir); err != nil {
		logging.ComponentErrorEvent("extproc", "config_watcher_error", map[string]interface{}{
			"stage": "watch_dir",
			"dir":   cfgDir,
			"error": err.Error(),
		})
		_ = watcher.Close()
		return nil, "", false
	}

	_ = watcher.Add(cfgFile)
	return watcher, cfgDir, true
}

func (l *configFileReloadLoop) run(ctx context.Context) bool {
	for {
		select {
		case <-ctx.Done():
			return false
		case ev, ok := <-l.watcher.Events:
			if !ok {
				return false
			}
			if !l.isReloadEvent(ev) {
				continue
			}
			if configPathUsesSymlink(l.cfgFile) {
				return true
			}
			l.scheduleReload(ctx, ev)
		case err, ok := <-l.watcher.Errors:
			if !ok {
				return false
			}
			logging.ComponentErrorEvent("extproc", "config_watcher_error", map[string]interface{}{
				"stage": "watch_loop",
				"error": err.Error(),
			})
		}
	}
}

func (l *configFileReloadLoop) isReloadEvent(ev fsnotify.Event) bool {
	logging.ComponentDebugEvent("extproc", "config_watcher_event", map[string]interface{}{
		"name": ev.Name,
		"op":   ev.Op.String(),
	})
	return isConfigMutationOp(ev.Op) && shouldReloadForConfigEvent(l.cfgFile, l.cfgDir, ev.Name)
}

func isConfigMutationOp(op fsnotify.Op) bool {
	return op&(fsnotify.Write|fsnotify.Create|fsnotify.Rename|fsnotify.Remove|fsnotify.Chmod) != 0
}

func shouldReloadForConfigEvent(cfgFile, cfgDir, eventPath string) bool {
	if eventPath == "" {
		return false
	}

	cleanEventPath := filepath.Clean(eventPath)
	if cleanEventPath == filepath.Clean(cfgFile) {
		return true
	}

	if filepath.Dir(cleanEventPath) != filepath.Clean(cfgDir) {
		return false
	}

	base := filepath.Base(cleanEventPath)
	if base == filepath.Base(cfgFile) {
		return true
	}
	if strings.HasPrefix(base, ".vllm-sr-write-check-") {
		return false
	}

	return strings.HasPrefix(base, "..data")
}

func (l *configFileReloadLoop) scheduleReload(ctx context.Context, ev fsnotify.Event) {
	if l.pending && time.Since(l.last) <= configReloadDebounceWindow {
		logging.ComponentDebugEvent("extproc", "config_reload_debounced", map[string]interface{}{
			"file": ev.Name,
		})
		return
	}
	finish, ok := l.server.lifecycle.startReload()
	if !ok {
		return
	}

	l.pending = true
	l.last = time.Now()
	logging.ComponentEvent("extproc", "config_reload_scheduled", map[string]interface{}{
		"file":     ev.Name,
		"event":    ev.Op.String(),
		"delay_ms": int(configReloadSettleDelay / time.Millisecond),
	})
	goSafely("config_reload_debouncer", func() {
		defer finish()
		_ = l.reloadAfterSettle(ctx, nil)
	})
}

func (l *configFileReloadLoop) reloadAfterSettle(ctx context.Context, expected *configFileRevision) error {
	timer := time.NewTimer(configReloadSettleDelay)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
	}
	logging.ComponentDebugEvent("extproc", "config_reload_triggered", map[string]interface{}{
		"file": l.cfgFile,
	})
	l.logConfigFileStat()

	if err := l.server.reloadRouterFromFileRevision(l.cfgFile, expected); err != nil {
		if errors.Is(err, errConfigReloadSuperseded) {
			logging.ComponentEvent("extproc", "config_reload_superseded", map[string]interface{}{"file": l.cfgFile})
			return err
		}
		l.logReloadFailure(err)
		return err
	}
	l.logReloadSuccess()
	return nil
}

func (l *configFileReloadLoop) logConfigFileStat() {
	info, err := os.Stat(l.cfgFile)
	if err != nil {
		logging.ComponentDebugEvent("extproc", "config_file_stat_failed", map[string]interface{}{
			"file":  l.cfgFile,
			"error": err.Error(),
		})
		return
	}

	logging.ComponentDebugEvent("extproc", "config_file_stat", map[string]interface{}{
		"file":       l.cfgFile,
		"size_bytes": info.Size(),
		"mod_time":   info.ModTime().Format("2006-01-02 15:04:05"),
	})
}

func (l *configFileReloadLoop) logReloadFailure(err error) {
	event := map[string]interface{}{
		"file":  l.cfgFile,
		"error": err.Error(),
	}
	if strings.Contains(err.Error(), "model download preflight failed") {
		event["stage"] = "model_download"
	}
	logging.ComponentErrorEvent("extproc", "config_reload_failed", event)
}

func (l *configFileReloadLoop) logReloadSuccess() {
	newRouter := l.server.service.GetRouter()
	event := map[string]interface{}{
		"file": l.cfgFile,
	}
	if newRouter != nil && newRouter.Config != nil {
		event["decision_count"] = len(newRouter.Config.Decisions)
	}
	logging.ComponentEvent("extproc", "config_reloaded", event)
}
