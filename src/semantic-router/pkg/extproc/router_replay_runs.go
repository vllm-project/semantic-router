package extproc

import (
	"context"
	"errors"
	"maps"
	"net/url"
	"sort"
	"strings"
	"sync"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

const (
	routerReplayRunsPath = routerReplayAPIBasePath + "/runs"
	routerReplayRunPath  = routerReplayAPIBasePath + "/run"
)

// replayRunsDefaultWindow is the window the runs list reads without since.
const replayRunsDefaultWindow = 24 * time.Hour

// replayRunList is every run the filters select in a window, newest first,
// the window's start, and for each run the record whose prompt is its task.
// tasks keeps the tasks its pages have read, so each is read once.
type replayRunList struct {
	runs    []routerreplay.RunSummary
	prompts map[string]string
	since   time.Time
	tasks   *replayRunTasks
}

// replayRunTasks are the prompts read for a list's pages, by record id.
type replayRunTasks struct {
	mu       sync.Mutex
	byRecord map[string]string
}

// handleRouterReplayRunsAPI serves GET /api/v1/observability/replays/runs:
// one summary per agent run, a session, over the filtered records of a window
// back from now. Every page of one filter and window comes from the window's
// last finished scan, refreshed in the background.
func (r *OpenAIRouter) handleRouterReplayRunsAPI(ctx context.Context, method string, rawQuery string) *ext_proc.ProcessingResponse {
	if method != "GET" {
		return r.createErrorResponse(405, "method not allowed")
	}
	values, err := url.ParseQuery(rawQuery)
	if err != nil {
		return r.createErrorResponse(400, "invalid query parameters")
	}
	window, err := parseReplayRunsWindow(strings.TrimSpace(values.Get("since")), time.Now())
	if err != nil {
		return r.createErrorResponse(400, err.Error())
	}
	values.Del("since")
	query, err := parseRouterReplayListQuery(values.Encode())
	if err != nil {
		return r.createErrorResponse(400, err.Error())
	}
	key := query.filters.cacheKey() + "|" + window.String()
	list, refreshedAt, err := r.replayRuns.get(ctx, key, func(ctx context.Context) (replayRunList, error) {
		filters := query.filters
		filters.since, filters.hasSession = time.Now().Add(-window), true
		return r.queryRouterReplayRuns(ctx, filters)
	})
	if err != nil {
		return r.createErrorResponse(500, "router replay storage query failed")
	}
	payload := r.pageRouterReplayRuns(ctx, list, query)
	payload.RefreshedAt = refreshedAt.UTC().Format(time.RFC3339)
	payload.Since = list.since.UTC().Format(time.RFC3339)
	return r.createJSONResponse(200, payload)
}

// parseReplayRunsWindow reads since as the routing-memory API does: empty is
// the default window, and 24h, 90m or 7d a window back from each scan. An
// RFC 3339 time reads the window back to it, to the minute, so the instants a
// client computes once a minute for one window share its scan.
func parseReplayRunsWindow(since string, now time.Time) (time.Duration, error) {
	if since == "" {
		return replayRunsDefaultWindow, nil
	}
	window, err := parseRoutingMemoryWindow(since)
	if err != nil {
		return 0, err
	}
	if window.relative > 0 {
		return window.relative, nil
	}
	return max(now.Sub(window.filters.Since).Truncate(time.Minute), time.Minute), nil
}

// handleRouterReplayRunAPI serves GET /api/v1/observability/replays/run?session_id={id}:
// one agent run as a tree of its agents and their calls, across recipes.
func (r *OpenAIRouter) handleRouterReplayRunAPI(ctx context.Context, method string, rawQuery string) *ext_proc.ProcessingResponse {
	if method != "GET" {
		return r.createErrorResponse(405, "method not allowed")
	}
	values, err := url.ParseQuery(rawQuery)
	if err != nil {
		return r.createErrorResponse(400, "invalid query parameters")
	}
	sessionID := strings.TrimSpace(values.Get("session_id"))
	if sessionID == "" {
		return r.createErrorResponse(400, "session_id is required")
	}
	tree, refreshedAt, err := r.replayRunTrees.getWithin(ctx, sessionID, replayRunTreeEntries, func(ctx context.Context) (routerreplay.RunResponse, error) {
		return r.buildRouterReplayRunTree(ctx, sessionID)
	})
	if errors.Is(err, errReplayRunNotFound) {
		return r.createErrorResponse(404, "run not found")
	}
	if err != nil {
		return r.createErrorResponse(500, "router replay storage query failed")
	}
	tree.RefreshedAt = refreshedAt.UTC().Format(time.RFC3339)
	return r.createJSONResponse(200, tree)
}

// replayRunTreeEntries is the most sessions whose run tree a router keeps: a
// long session's tree is megabytes.
const replayRunTreeEntries = 8

// errReplayRunNotFound is a session without records, which keeps no tree, so
// the session's first records show at the next read.
var errReplayRunNotFound = errors.New("run not found")

// buildRouterReplayRunTree reads one session's records and builds its run.
func (r *OpenAIRouter) buildRouterReplayRunTree(ctx context.Context, sessionID string) (routerreplay.RunResponse, error) {
	records, err := r.queryRouterReplayRun(ctx, sessionID)
	if err != nil {
		return routerreplay.RunResponse{}, err
	}
	if len(records) == 0 {
		return routerreplay.RunResponse{}, errReplayRunNotFound
	}
	builder := newReplayRunBuilder(sessionID)
	for _, record := range records {
		builder.add(record)
	}
	builder.toolReports = r.toolEvents.Session(sessionID)
	summary, calls := builder.build()
	// A lean read leaves the prompts out; the task is the first main call's.
	if summary.Prompt == "" && builder.firstMain.recordID != "" {
		if prompt, ok := r.routerReplayPrompts(ctx, []string{builder.firstMain.recordID})[builder.firstMain.recordID]; ok {
			summary.Prompt = looper.WithoutSystemReminders(prompt)
		}
	}
	return routerreplay.RunResponse{Object: "router_replay.run", Run: summary, Calls: calls}, nil
}

// queryRouterReplayRun reads one session's records for its run. A store that
// can leaves out the bodies, the prompts and the tool payloads, which the run
// does not show and which for a long agent session are most of what it holds;
// any other store answers with full records.
func (r *OpenAIRouter) queryRouterReplayRun(ctx context.Context, sessionID string) ([]routerreplay.RoutingRecord, error) {
	var records []routerreplay.RoutingRecord
	for _, reader := range r.routerReplayReaders() {
		page, supported, err := reader.QueryRun(ctx, store.QueryFilters{SessionID: sessionID})
		if err != nil {
			return nil, err
		}
		if !supported {
			if page, err = r.queryRouterReplaySessionIn(ctx, reader, sessionID); err != nil {
				return nil, err
			}
		}
		records = append(records, page...)
	}
	return sortRouterReplayRecords(records), nil
}

func (r *OpenAIRouter) queryRouterReplayRuns(ctx context.Context, filters routerReplayFilters) (replayRunList, error) {
	search := strings.ToLower(filters.search)
	builders := make(map[string]*replayRunBuilder)
	for _, reader := range r.routerReplayReaders() {
		if err := reader.ScanRunList(ctx, filters.storageFilters(), func(record routerreplay.RoutingRecord) error {
			if record.SessionID == "" || !doesRouterReplayRecordMatchFilters(record, filters, search) {
				return nil
			}
			builder := builders[record.SessionID]
			if builder == nil {
				builder = newReplayRunBuilder(record.SessionID)
				builders[record.SessionID] = builder
			}
			builder.add(record)
			return nil
		}); err != nil {
			return replayRunList{}, err
		}
	}
	list := replayRunList{
		runs:    make([]routerreplay.RunSummary, 0, len(builders)),
		prompts: make(map[string]string, len(builders)),
		since:   filters.since,
		tasks:   &replayRunTasks{byRecord: map[string]string{}},
	}
	for sessionID, builder := range builders {
		if builder.sidesOnly() {
			continue
		}
		builder.toolReports = r.toolEvents.Session(sessionID)
		summary, _ := builder.build()
		list.runs = append(list.runs, summary)
		list.prompts[sessionID] = builder.firstMain.recordID
	}
	sort.Slice(list.runs, func(i, j int) bool {
		if list.runs[i].EndedAt.Equal(list.runs[j].EndedAt) {
			return list.runs[i].SessionID < list.runs[j].SessionID
		}
		return list.runs[i].EndedAt.After(list.runs[j].EndedAt)
	})
	return list, nil
}

// pageRouterReplayRuns copies one page out of the shared list, then fills in
// the task of each run whose prompt the scan left out: from the list's tasks,
// else in one read of the prompts its page still needs.
func (r *OpenAIRouter) pageRouterReplayRuns(ctx context.Context, list replayRunList, query routerReplayListQuery) routerreplay.RunListResponse {
	payload := pageReplayRuns(list.runs, query)
	payload.Data = append(make([]routerreplay.RunSummary, 0, len(payload.Data)), payload.Data...)
	list.tasks.mu.Lock()
	defer list.tasks.mu.Unlock()
	var missing []string
	for _, run := range payload.Data {
		id := list.prompts[run.SessionID]
		if _, known := list.tasks.byRecord[id]; run.Prompt == "" && id != "" && !known {
			missing = append(missing, id)
		}
	}
	if len(missing) > 0 {
		read := r.routerReplayPrompts(ctx, missing)
		for _, id := range missing {
			if prompt, ok := read[id]; ok {
				list.tasks.byRecord[id] = looper.WithoutSystemReminders(prompt)
			}
		}
	}
	for index, run := range payload.Data {
		if task, ok := list.tasks.byRecord[list.prompts[run.SessionID]]; run.Prompt == "" && ok {
			payload.Data[index].Prompt = task
		}
	}
	return payload
}

// routerReplayPrompts reads the prompts of these records from every reader
// that holds them. A reader that fails leaves its records out: the list shows
// those runs without their task.
func (r *OpenAIRouter) routerReplayPrompts(ctx context.Context, ids []string) map[string]string {
	prompts := make(map[string]string, len(ids))
	for _, reader := range r.routerReplayReaders() {
		read, err := reader.RecordPrompts(ctx, ids)
		if err != nil {
			logging.ComponentWarnEvent("extproc", "replay_prompt_read_failed", map[string]interface{}{"error": err.Error()})
			continue
		}
		maps.Copy(prompts, read)
	}
	return prompts
}

func pageReplayRuns(runs []routerreplay.RunSummary, query routerReplayListQuery) routerreplay.RunListResponse {
	total := len(runs)
	offset := min(query.offset, total)
	end := min(offset+query.limit, total)
	payload := routerreplay.RunListResponse{
		Object: "router_replay.runs", Count: end - offset, Total: total,
		Limit: query.limit, Offset: offset, HasMore: end < total, Data: runs[offset:end],
	}
	if payload.HasMore {
		next := end
		payload.NextOffset = &next
	}
	return payload
}
