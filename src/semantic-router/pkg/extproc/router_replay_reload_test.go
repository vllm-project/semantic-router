package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/testutil/storagetest"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/binding"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/postgres"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
)

const memoryReplayDocument = `version: v0.5
providers:
  models:
    - name: m1
      backend_refs:
        - endpoint: 127.0.0.1:8000
global:
  services:
    router_replay:
      store_backend: memory
      ttl_seconds: 3600
`

// A reload of the configuration file, as a Dashboard save makes, keeps the
// records of the memory Replay store; one that changes ttl_seconds, and a
// restart, start it empty.
func TestAReloadKeepsTheMemoryReplayRecords(t *testing.T) {
	t.Setenv(configsnapshot.HistoryDirEnv, t.TempDir())
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	cfg := parseReplayConfig(t, dir, memoryReplayDocument)
	router, err := buildOpenAIRouterFromConfig(cfg)
	require.NoError(t, err)
	server := &Server{configPath: path, runtime: routerruntime.NewRegistry(cfg)}
	snapshot, err := server.configManager().Install(context.Background(), configsnapshot.Update{
		Origin: configsnapshot.Origin{Source: configsnapshot.SourceStartup}, Config: cfg,
	})
	require.NoError(t, err)
	server.service = newRouterServiceWithSnapshot(router, snapshot)
	id, err := router.ReplayRecorder.AddRecord(routerreplay.RoutingRecord{ID: "before-the-save"})
	require.NoError(t, err)

	reload := func(document string) *OpenAIRouter {
		t.Helper()
		require.NoError(t, os.WriteFile(path, []byte(document), 0o600))
		require.NoError(t, server.reloadRouterFromFile(path))
		return server.service.GetRouter()
	}
	saved := reload(strings.Replace(memoryReplayDocument, "127.0.0.1:8000", "127.0.0.1:8001", 1))
	require.NotSame(t, router, saved, "the save built no new generation")
	_, found := saved.ReplayRecorder.GetRecord(id)
	require.True(t, found, "the save lost the memory store's records")

	retimed := reload(strings.Replace(memoryReplayDocument, "ttl_seconds: 3600", "ttl_seconds: 600", 1))
	_, found = retimed.ReplayRecorder.GetRecord(id)
	require.False(t, found, "a store with another TTL kept the old records")
	_, err = retimed.ReplayRecorder.AddRecord(routerreplay.RoutingRecord{ID: "before-the-restart"})
	require.NoError(t, err)

	require.NoError(t, server.service.Close())
	restarted := replayRuntimeRouter(t, parseReplayConfig(t, dir, strings.Replace(memoryReplayDocument, "ttl_seconds: 3600", "ttl_seconds: 600", 1)))
	_, found = restarted.ReplayRecorder.GetRecord("before-the-restart")
	require.False(t, found, "the records outlived every generation that held them")
}

// A client that reads the Postgres Replay table, such as a backup, holds up
// neither the start of a Router nor a reload.
//
// StorageIntegration: postgres
func TestAReadOfTheReplayTableHoldsUpNoStartOrReload(t *testing.T) {
	storagetest.Require(t, "postgres")
	raw := os.Getenv("ROUTER_REPLAY_TEST_POSTGRES_CONFIG")
	if raw == "" {
		storagetest.Unavailable(t, "postgres", "set ROUTER_REPLAY_TEST_POSTGRES_CONFIG to run against PostgreSQL")
	}
	var postgresConfig map[string]any
	require.NoError(t, json.Unmarshal([]byte(raw), &postgresConfig))
	table := fmt.Sprintf("replay_reload_%d", time.Now().UnixNano())
	postgresConfig["table_name"] = table
	connection, err := json.Marshal(postgresConfig)
	require.NoError(t, err)
	document := strings.Replace(memoryReplayDocument, "store_backend: memory", "store_backend: postgres\n      postgres: "+string(connection), 1)

	t.Setenv(configsnapshot.HistoryDirEnv, t.TempDir())
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	first := replayRuntimeRouter(t, parseReplayConfig(t, dir, document))
	_, err = first.ReplayRecorder.AddRecord(routerreplay.RoutingRecord{ID: "before"})
	require.NoError(t, err)

	var databaseConfig postgres.Config
	require.NoError(t, json.Unmarshal(connection, &databaseConfig))
	runtimeConfig, err := postgres.NewRuntimeConfig(&databaseConfig, table)
	require.NoError(t, err)
	db, err := postgres.OpenDB(t.Context(), runtimeConfig)
	require.NoError(t, err)
	t.Cleanup(func() {
		_, dropErr := db.Exec("DROP TABLE IF EXISTS " + table)
		require.NoError(t, dropErr)
		_ = db.Close()
	})
	reader, err := db.Begin()
	require.NoError(t, err)
	defer func() { _ = reader.Rollback() }()
	var count int
	require.NoError(t, reader.QueryRow("SELECT count(*) FROM "+table).Scan(&count))
	require.Equal(t, 1, count)

	cfg := parseReplayConfig(t, dir, document)
	router, err := buildOpenAIRouterFromConfig(cfg)
	require.NoError(t, err, "a Router did not start")
	server := &Server{configPath: path, runtime: routerruntime.NewRegistry(cfg)}
	snapshot, err := server.configManager().Install(context.Background(), configsnapshot.Update{
		Origin: configsnapshot.Origin{Source: configsnapshot.SourceStartup}, Config: cfg,
	})
	require.NoError(t, err)
	server.service = newRouterServiceWithSnapshot(router, snapshot)
	t.Cleanup(func() { require.NoError(t, server.service.Close()) })
	require.NoError(t, os.WriteFile(path, []byte(strings.Replace(document, "127.0.0.1:8000", "127.0.0.1:8001", 1)), 0o600))
	require.NoError(t, server.reloadRouterFromFile(path))
	reloaded := server.service.GetRouter()
	require.NotSame(t, router, reloaded)
	_, err = reloaded.ReplayRecorder.AddRecord(routerreplay.RoutingRecord{ID: "after"})
	require.NoError(t, err)
}

// A decision named global keeps its memory store apart from the store of the
// requests that match no decision, so each keeps its own max_records.
func TestADecisionNamedGlobalKeepsItsOwnMemoryStore(t *testing.T) {
	cfg := withGlobalPlugins(t, &config.RouterConfig{
		RouterReplay: config.RouterReplayConfig{StoreBackend: "memory"},
		IntelligentRouting: config.IntelligentRouting{Decisions: []config.Decision{{
			Name: "global", ModelRefs: []config.ModelRef{{Model: "m"}},
			Plugins: []config.DecisionPlugin{replayTestPlugin(map[string]interface{}{"enabled": true, "max_records": 1})},
		}}},
	}, replayTestPlugin(map[string]interface{}{"enabled": true, "max_records": 3}))
	cfg.ConfigBaseDir = t.TempDir()
	router := replayRuntimeRouter(t, cfg)
	first, err := router.ReplayRecorder.AddRecord(routerreplay.RoutingRecord{ID: "first"})
	require.NoError(t, err)
	_, err = router.ReplayRecorders["global"].AddRecord(routerreplay.RoutingRecord{ID: "decision"})
	require.NoError(t, err)
	_, found := router.ReplayRecorder.GetRecord(first)
	require.True(t, found, "the decision named global evicted the fallback store's record")
}

// A reload that is rejected leaves the serving memory store as it was: the
// candidate's smaller max_records takes effect only when it activates, as an
// accepted reload shows.
func TestARejectedReloadKeepsTheMemoryStoreCapacity(t *testing.T) {
	t.Setenv(configsnapshot.HistoryDirEnv, t.TempDir())
	dir := t.TempDir()
	path := filepath.Join(dir, "config.yaml")
	document := memoryReplayDocument + `  plugins:
    - type: router_replay
      configuration:
        enabled: true
        max_records: 3
`
	cfg := parseReplayConfig(t, dir, document)
	router, err := buildOpenAIRouterFromConfig(cfg)
	require.NoError(t, err)
	server := &Server{configPath: path, runtime: routerruntime.NewRegistry(cfg)}
	snapshot, err := server.configManager().Install(context.Background(), configsnapshot.Update{
		Origin: configsnapshot.Origin{Source: configsnapshot.SourceStartup}, Config: cfg,
	})
	require.NoError(t, err)
	server.service = newRouterServiceWithSnapshot(router, snapshot)
	var ids []string
	for _, id := range []string{"one", "two", "three"} {
		kept, err := router.ReplayRecorder.AddRecord(routerreplay.RoutingRecord{ID: id})
		require.NoError(t, err)
		ids = append(ids, kept)
	}

	rejected := strings.Replace(document, "max_records: 3", "max_records: 1", 1) + `  stores:
    memory:
      reflection:
        algorithm: not-a-registered-filter
`
	require.NoError(t, os.WriteFile(path, []byte(rejected), 0o600))
	require.ErrorContains(t, server.reloadRouterFromFile(path), "not-a-registered-filter")
	require.Same(t, router, server.service.GetRouter())
	for _, id := range ids {
		_, found := router.ReplayRecorder.GetRecord(id)
		require.True(t, found, "the rejected reload dropped record %s", id)
	}

	accepted := strings.Replace(document, "max_records: 3", "max_records: 1", 1)
	require.NoError(t, os.WriteFile(path, []byte(accepted), 0o600))
	require.NoError(t, server.reloadRouterFromFile(path))
	resized := server.service.GetRouter()
	require.NotSame(t, router, resized)
	_, found := resized.ReplayRecorder.GetRecord(ids[0])
	require.False(t, found, "the accepted reload kept the old max_records")
	_, found = resized.ReplayRecorder.GetRecord(ids[2])
	require.True(t, found, "the accepted reload dropped the newest record")
}

func TestReplayRetentionFollowsActivatedReload(t *testing.T) {
	for _, tc := range []struct {
		name         string
		limit        int
		superseded   bool
		unopenedFile bool
		wantRecords  []string
	}{
		{"same-limit-superseded", 5, true, false, []string{"5", "4", "3", "2", "1"}},
		{"lower-limit-activated", 2, false, false, []string{"5", "4"}},
		{"lower-limit-superseded/shared-file", 2, true, false, []string{"5", "4", "3", "2", "1"}},
		{"lower-limit-superseded/unopened-file", 2, true, true, []string{"5", "4", "3", "2", "1"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer stubReloadSeams(t)()
			dir := t.TempDir()
			configPath := filepath.Join(dir, "router.yaml")
			replayPath := filepath.Join(replayStateDir(dir), "router-replay.jsonl")
			saved, err := store.OpenFileStore(replayPath, 5, 0)
			require.NoError(t, err)
			t.Cleanup(func() { _ = saved.Close() })
			now := time.Now()
			for i, id := range []string{"1", "2", "3", "4", "5"} {
				_, addErr := saved.Add(t.Context(), store.Record{
					ID: id, Timestamp: now.Add(time.Duration(i) * time.Millisecond), LifecycleState: store.LifecycleCompleted,
				})
				require.NoError(t, addErr)
			}
			require.NoError(t, saved.Close())

			makeConfig := func(backend string, limit int) *config.RouterConfig {
				return withGlobalPlugins(t, &config.RouterConfig{
					ConfigBaseDir: dir,
					RouterReplay:  config.RouterReplayConfig{StoreBackend: backend},
				}, replayTestPlugin(map[string]interface{}{
					"enabled": true, "prompt_capture": "none", "max_records": limit,
				}))
			}
			makeRouter := func(cfg *config.RouterConfig) *OpenAIRouter {
				recorders, fallback, shared, runtimeErr := createReplayRuntime(cfg)
				require.NoError(t, runtimeErr)
				require.NotNil(t, fallback)
				resources := newResourceScope()
				resources.add(func() error { return closeReplayRecorders(fallback, recorders, shared) })
				return &OpenAIRouter{Config: cfg, ReplayRecorders: recorders, ReplayRecorder: fallback, ReplayStoreShared: shared, resources: resources}
			}

			backend := "file"
			if tc.unopenedFile {
				backend = "memory"
			}
			active := makeConfig(backend, 5)
			writeReloadTestDocument(t, configPath, "active", active)
			previous := makeRouter(active)
			server := &Server{runtime: routerruntime.NewRegistry(active), service: NewRouterService(previous)}
			t.Cleanup(func() { _ = server.service.Close() })
			if !tc.unopenedFile {
				require.Equal(t, []string{"5", "4", "3", "2", "1"}, replayHistoryIDs(previous.ReplayRecorder.ListAllRecords()))
			}

			candidate := makeConfig("file", tc.limit)
			writeReloadTestDocument(t, configPath, "candidate", candidate)
			parseReloadConfig = func(string) (*config.RouterConfig, error) { return candidate, nil }
			ensureReloadConfigModels = func(*config.RouterConfig) error { return nil }
			buildReloadRouter = func(cfg *config.RouterConfig, _ ...*binding.Pool) (*OpenAIRouter, error) {
				router := makeRouter(cfg)
				require.True(t, router.ReplayStoreShared)
				if tc.superseded {
					writeReloadTestDocument(t, configPath, "active", active)
				}
				return router, nil
			}

			err = server.reloadRouterFromFile(configPath)
			serving := server.service.GetRouter()
			if tc.superseded {
				require.ErrorIs(t, err, errConfigReloadSuperseded)
				require.Same(t, previous, serving)
			} else {
				require.NoError(t, err)
				require.Same(t, candidate, serving.Config)
			}
			if !tc.unopenedFile {
				liveIDs := replayHistoryIDs(serving.ReplayRecorder.ListAllRecords())
				require.Equal(t, tc.wantRecords, liveIDs, "history in the serving router")
			}
			require.NoError(t, server.service.Close())

			reopened, err := store.OpenFileStore(replayPath, 5, 0)
			require.NoError(t, err)
			t.Cleanup(func() { _ = reopened.Close() })
			records, err := reopened.List(t.Context())
			require.NoError(t, err)
			require.Equal(t, tc.wantRecords, replayHistoryIDs(records), "history after reopening the file")
		})
	}
}

// The file store expires records by the TTL of the configuration that serves:
// a reload that raises it keeps the records the old TTL would have dropped at
// shutdown, and a later candidate that is superseded changes nothing.
func TestReplayTTLFollowsActivatedReload(t *testing.T) {
	for _, tc := range []struct {
		name          string
		supersededTTL int
	}{
		{"raised-ttl-activated", 0},
		{"lower-ttl-superseded", 4},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer stubReloadSeams(t)()
			dir := t.TempDir()
			configPath := filepath.Join(dir, "router.yaml")
			replayPath := filepath.Join(replayStateDir(dir), "router-replay.jsonl")
			makeConfig := func(ttl int) *config.RouterConfig {
				return withGlobalPlugins(t, &config.RouterConfig{
					ConfigBaseDir: dir,
					RouterReplay:  config.RouterReplayConfig{StoreBackend: "file", TTLSeconds: ttl},
				}, replayTestPlugin(map[string]interface{}{
					"enabled": true, "prompt_capture": "none", "max_records": 5,
				}))
			}
			makeRouter := func(cfg *config.RouterConfig) *OpenAIRouter {
				recorders, fallback, shared, runtimeErr := createReplayRuntime(cfg)
				require.NoError(t, runtimeErr)
				require.True(t, shared)
				resources := newResourceScope()
				resources.add(func() error { return closeReplayRecorders(fallback, recorders, shared) })
				return &OpenAIRouter{Config: cfg, ReplayRecorders: recorders, ReplayRecorder: fallback, ReplayStoreShared: shared, resources: resources}
			}
			initial := makeConfig(4)
			writeReloadTestDocument(t, configPath, "initial", initial)
			server := &Server{runtime: routerruntime.NewRegistry(initial), service: NewRouterService(makeRouter(initial))}
			t.Cleanup(func() { _ = server.service.Close() })
			add := func(id string, age time.Duration) {
				_, addErr := server.service.GetRouter().ReplayRecorder.AddRecord(routerreplay.RoutingRecord{
					ID: id, Timestamp: time.Now().Add(-age), LifecycleState: store.LifecycleCompleted,
				})
				require.NoError(t, addErr)
			}
			ensureReloadConfigModels = func(*config.RouterConfig) error { return nil }

			add("past-both", 2*time.Minute)
			add("before-reload", 10*time.Second)
			active := makeConfig(60)
			writeReloadTestDocument(t, configPath, "active", active)
			parseReloadConfig = func(string) (*config.RouterConfig, error) { return active, nil }
			buildReloadRouter = func(cfg *config.RouterConfig, _ ...*binding.Pool) (*OpenAIRouter, error) {
				return makeRouter(cfg), nil
			}
			require.NoError(t, server.reloadRouterFromFile(configPath))
			require.Same(t, active, server.service.GetRouter().Config)
			add("after-reload", 10*time.Second)

			if tc.supersededTTL > 0 {
				serving := server.service.GetRouter()
				candidate := makeConfig(tc.supersededTTL)
				writeReloadTestDocument(t, configPath, "candidate", candidate)
				parseReloadConfig = func(string) (*config.RouterConfig, error) { return candidate, nil }
				buildReloadRouter = func(cfg *config.RouterConfig, _ ...*binding.Pool) (*OpenAIRouter, error) {
					router := makeRouter(cfg)
					writeReloadTestDocument(t, configPath, "active", active)
					return router, nil
				}
				require.ErrorIs(t, server.reloadRouterFromFile(configPath), errConfigReloadSuperseded)
				require.Same(t, serving, server.service.GetRouter())
			}
			require.NoError(t, server.service.Close())

			// A reopen without a TTL shows what the shutdown left in the file.
			reopened, err := store.OpenFileStore(replayPath, 5, 0)
			require.NoError(t, err)
			t.Cleanup(func() { _ = reopened.Close() })
			records, err := reopened.List(t.Context())
			require.NoError(t, err)
			require.Equal(t, []string{"after-reload", "before-reload"}, replayHistoryIDs(records))
		})
	}
}

func replayHistoryIDs(records []store.Record) []string {
	ids := make([]string, len(records))
	for i, record := range records {
		ids[i] = record.ID
	}
	return ids
}
