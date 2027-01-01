package extproc

import (
	"context"
	"fmt"
	"net/url"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

const (
	routerReplayAggregatePath    = routerReplayAPIBasePath + "/aggregate"
	routerReplayDefaultListLimit = 20
	routerReplayMaxListLimit     = 100
)

// routerReplayHarnesses are the values a harness filter lists.
var routerReplayHarnesses = []string{
	store.HarnessClaudeCode, store.HarnessCodex, store.HarnessOpenCode, store.HarnessDeepSeekHarness, store.HarnessPi,
	store.HarnessCursor, store.HarnessOpenClaw, store.HarnessAntigravity, store.HarnessCopilotCLI, store.HarnessAPIClient,
}

type routerReplayFilters struct {
	search      string
	recipe      string
	decision    string
	model       string
	cacheStatus string
	sessionID   string
	turnID      string
	// hasSession keeps the records that belong to a session, as the
	// Sessions view lists them.
	hasSession bool
	// harness is a sorted, comma-separated list of routerReplayHarnesses.
	harness string
	since   time.Time
	review  routerReplayReviewFilters
}

// cacheKey names the filters in one canonical form, so that two spellings of
// one query share a cached answer.
func (filters routerReplayFilters) cacheKey() string {
	values := url.Values{}
	for key, value := range map[string]string{
		"search": filters.search, "recipe": filters.recipe, "decision": filters.decision,
		"model": filters.model, "cache_status": filters.cacheStatus, "session_id": filters.sessionID,
		"turn_id": filters.turnID, "harness": filters.harness, "request_kind": filters.review.requestKind,
		"review_status": filters.review.status, "review_outcome": filters.review.outcome,
		"review_risk": filters.review.risk,
	} {
		if value != "" {
			values.Set(key, value)
		}
	}
	if !filters.since.IsZero() {
		values.Set("since", filters.since.UTC().Format(time.RFC3339Nano))
	}
	if filters.hasSession {
		values.Set("has_session", "true")
	}
	return values.Encode()
}

type routerReplayListQuery struct {
	filters     routerReplayFilters
	limit       int
	offset      int
	showDetails bool
}

type routerReplayListResponse = routerreplay.ListResponse

// handleRouterReplayAPI serves read-only endpoints for router replay records.
// Reads end with ctx: a caller that leaves stops the storage queries it began.
func (r *OpenAIRouter) handleRouterReplayAPI(ctx context.Context, method string, path string) *ext_proc.ProcessingResponse {
	normalizedPath, rawQuery := splitRouterReplayRequestPath(path)
	if normalizedPath == routingMemoryAPIBasePath || strings.HasPrefix(normalizedPath, routingMemoryAPIBasePath+"/") {
		return r.handleRoutingMemoryAPI(ctx, method, normalizedPath, rawQuery)
	}
	if !r.hasRouterReplayRecorders() {
		return nil
	}

	if !isRouterReplayPath(normalizedPath) {
		return nil
	}

	switch {
	case isRouterReplayListPath(normalizedPath):
		return r.handleRouterReplayListAPI(ctx, method, rawQuery)
	case normalizedPath == routerReplayAggregatePath:
		return r.handleRouterReplayAggregateAPI(ctx, method, rawQuery)
	case normalizedPath == routerReplayTrajectoryPath:
		return r.handleRouterReplayTrajectoryAPI(ctx, method, rawQuery)
	case normalizedPath == routerReplayRunsPath:
		return r.handleRouterReplayRunsAPI(ctx, method, rawQuery)
	case normalizedPath == routerReplayRunPath:
		return r.handleRouterReplayRunAPI(ctx, method, rawQuery)
	case normalizedPath == routerReplayModelsPath:
		return r.handleRouterReplayModelsAPI(method)
	case normalizedPath == routerReplayDatasetPath:
		return r.handleRouterReplayDatasetAPI(ctx, method, rawQuery)
	case normalizedPath == routerReplayJudgeTasksPath:
		return r.handleRouterReplayJudgeTasksAPI(ctx, method, rawQuery)
	case strings.HasPrefix(normalizedPath, routerReplayAPIBasePath+"/"):
		replayID := strings.TrimPrefix(normalizedPath, routerReplayAPIBasePath+"/")
		return r.handleRouterReplayRecordAPI(method, replayID)
	default:
		return nil
	}
}

func isRouterReplayPath(path string) bool {
	return isRouterReplayListPath(path) ||
		path == routerReplayAggregatePath ||
		strings.HasPrefix(path, routerReplayAPIBasePath+"/")
}

func (r *OpenAIRouter) hasRouterReplayRecorders() bool {
	return len(r.ReplayRecorders) > 0 || r.ReplayRecorder != nil
}

func splitRouterReplayRequestPath(path string) (string, string) {
	normalizedPath, rawQuery, hasQuery := strings.Cut(path, "?")
	if !hasQuery {
		return path, ""
	}
	return normalizedPath, rawQuery
}

func isRouterReplayListPath(path string) bool {
	return path == routerReplayAPIBasePath || path == routerReplayAPIBasePath+"/"
}

func (r *OpenAIRouter) handleRouterReplayListAPI(ctx context.Context, method string, rawQuery string) *ext_proc.ProcessingResponse {
	if method != "GET" {
		return r.createErrorResponse(405, "method not allowed")
	}

	query, err := parseRouterReplayListQuery(rawQuery)
	if err != nil {
		return r.createErrorResponse(400, err.Error())
	}

	payload, err := r.queryRouterReplayPage(ctx, query)
	if err != nil {
		return r.createErrorResponse(500, "router replay storage query failed")
	}
	withReplayDisposition(payload.Data)
	return r.createJSONResponse(200, payload)
}

func sortRouterReplayRecords(records []routerreplay.RoutingRecord) []routerreplay.RoutingRecord {
	sort.SliceStable(records, func(i, j int) bool {
		if records[i].Timestamp.Equal(records[j].Timestamp) {
			return records[i].ID > records[j].ID
		}
		return records[i].Timestamp.After(records[j].Timestamp)
	})
	return records
}

func (r *OpenAIRouter) handleRouterReplayRecordAPI(method string, replayID string) *ext_proc.ProcessingResponse {
	if method != "GET" {
		return r.createErrorResponse(405, "method not allowed")
	}
	if replayID == "" {
		return r.createErrorResponse(400, "replay id is required")
	}

	record, ok := r.findRouterReplayRecord(replayID)
	if !ok {
		return r.createErrorResponse(404, "replay record not found")
	}
	record.Disposition = replayDisposition(record)
	return r.createJSONResponse(200, record)
}

func (r *OpenAIRouter) findRouterReplayRecord(replayID string) (routerreplay.RoutingRecord, bool) {
	if r.ReplayStoreShared && r.ReplayRecorder != nil {
		return r.ReplayRecorder.GetRecord(replayID)
	}

	for _, recorder := range r.ReplayRecorders {
		if record, ok := recorder.GetRecord(replayID); ok {
			return record, true
		}
	}
	if r.ReplayRecorder != nil {
		return r.ReplayRecorder.GetRecord(replayID)
	}
	return routerreplay.RoutingRecord{}, false
}

func parseRouterReplayListQuery(rawQuery string) (routerReplayListQuery, error) {
	query := routerReplayListQuery{
		limit:       routerReplayDefaultListLimit,
		showDetails: false,
	}
	values, err := url.ParseQuery(rawQuery)
	if err != nil {
		return query, fmt.Errorf("invalid router replay query")
	}
	filters, err := parseRouterReplayFilters(values)
	if err != nil {
		return query, err
	}
	query.filters = filters

	if values.Has("limit") {
		limit, err := parseRouterReplayQueryInt(values, "limit", true)
		if err != nil {
			return query, err
		}
		if limit > routerReplayMaxListLimit {
			limit = routerReplayMaxListLimit
		}
		query.limit = limit
	}

	if values.Has("offset") {
		offset, err := parseRouterReplayQueryInt(values, "offset", false)
		if err != nil {
			return query, err
		}
		query.offset = offset
	}

	if values.Has("showDetails") {
		raw := strings.TrimSpace(values.Get("showDetails"))
		parsed, err := strconv.ParseBool(raw)
		if err != nil {
			return query, fmt.Errorf("showDetails must be a boolean")
		}
		query.showDetails = parsed
	}

	return query, nil
}

func parseRouterReplayFilters(values url.Values) (routerReplayFilters, error) {
	filters := routerReplayFilters{
		search:    strings.TrimSpace(values.Get("search")),
		recipe:    strings.TrimSpace(values.Get("recipe")),
		decision:  strings.TrimSpace(values.Get("decision")),
		model:     strings.TrimSpace(values.Get("model")),
		sessionID: strings.TrimSpace(values.Get("session_id")),
		turnID:    strings.TrimSpace(values.Get("turn_id")),
	}

	cacheStatus := strings.TrimSpace(values.Get("cache_status"))
	switch cacheStatus {
	case "", "all":
		filters.cacheStatus = ""
	case "cached", "streamed":
		filters.cacheStatus = cacheStatus
	default:
		return filters, fmt.Errorf("cache_status must be one of all, cached, or streamed")
	}

	if raw := strings.TrimSpace(values.Get("since")); raw != "" {
		since, err := time.Parse(time.RFC3339, raw)
		if err != nil {
			return filters, fmt.Errorf("since must be an RFC 3339 timestamp, such as 2026-11-15T15:00:00Z")
		}
		filters.since = since
	}

	if raw := strings.TrimSpace(values.Get("has_session")); raw != "" {
		hasSession, err := strconv.ParseBool(raw)
		if err != nil {
			return filters, fmt.Errorf("has_session must be true or false")
		}
		filters.hasSession = hasSession
	}

	harness, err := parseRouterReplayHarnesses(values)
	if err != nil {
		return filters, err
	}
	filters.harness = harness

	review, err := parseRouterReplayReviewFilters(values)
	filters.review = review
	return filters, err
}

// parseRouterReplayHarnesses reads the harness filter, comma-separated or
// repeated, as one sorted list without repeats.
func parseRouterReplayHarnesses(values url.Values) (string, error) {
	var harnesses []string
	for _, raw := range values["harness"] {
		for harness := range strings.SplitSeq(raw, ",") {
			harness = strings.TrimSpace(harness)
			if harness == "" {
				continue
			}
			if !slices.Contains(routerReplayHarnesses, harness) {
				return "", fmt.Errorf("harness must list one or more of %s", strings.Join(routerReplayHarnesses, ", "))
			}
			harnesses = append(harnesses, harness)
		}
	}
	slices.Sort(harnesses)
	return strings.Join(slices.Compact(harnesses), ","), nil
}

func parseRouterReplayQueryInt(values url.Values, key string, positiveOnly bool) (int, error) {
	value, err := strconv.Atoi(values.Get(key))
	if err != nil {
		return 0, fmt.Errorf("%s must be an integer", key)
	}
	if positiveOnly && value <= 0 {
		return 0, fmt.Errorf("%s must be greater than zero", key)
	}
	if !positiveOnly && value < 0 {
		return 0, fmt.Errorf("%s must be zero or greater", key)
	}
	return value, nil
}

func filterRouterReplayRecords(
	records []routerreplay.RoutingRecord,
	filters routerReplayFilters,
) []routerreplay.RoutingRecord {
	if filters == (routerReplayFilters{}) {
		return records
	}

	search := strings.ToLower(filters.search)
	filtered := make([]routerreplay.RoutingRecord, 0, len(records))
	for _, record := range records {
		if !doesRouterReplayRecordMatchFilters(record, filters, search) {
			continue
		}
		filtered = append(filtered, record)
	}
	return filtered
}

func doesRouterReplayRecordMatchFilters(
	record routerreplay.RoutingRecord,
	filters routerReplayFilters,
	search string,
) bool {
	matches := [...]bool{
		matchesOptionalCacheStatus(record, filters.cacheStatus),
		matchesOptionalValue(record.Decision, filters.decision),
		matchesOptionalValue(record.Recipe, filters.recipe),
		matchesOptionalModel(record, filters.model),
		matchesOptionalValue(record.SessionID, filters.sessionID),
		!filters.hasSession || record.SessionID != "",
		matchesOptionalTurn(record, filters.turnID),
		matchesOptionalHarness(record, filters.harness),
		filters.since.IsZero() || !record.Timestamp.Before(filters.since),
		filters.review.matches(record),
		matchesReplaySearch(record, search),
	}
	for _, match := range matches {
		if !match {
			return false
		}
	}
	return true
}

func matchesOptionalCacheStatus(record routerreplay.RoutingRecord, cacheStatus string) bool {
	return cacheStatus == "" || hasMatchingCacheStatus(record, cacheStatus)
}

func matchesOptionalValue(value, filter string) bool {
	return filter == "" || value == filter
}

func matchesOptionalModel(record routerreplay.RoutingRecord, model string) bool {
	return model == "" || doesModelMatch(record, model)
}

// matchesOptionalTurn keeps the requests one agent turn sent and the ones it
// started, such as its approval reviews, as the Postgres store filters them.
func matchesOptionalTurn(record routerreplay.RoutingRecord, turnID string) bool {
	return turnID == "" || record.TurnID == turnID || record.ParentTurnID == turnID
}

func matchesOptionalHarness(record routerreplay.RoutingRecord, harness string) bool {
	return harness == "" || store.HarnessListed(harness, store.FilterHarness(record))
}

func matchesReplaySearch(record routerreplay.RoutingRecord, search string) bool {
	if search == "" {
		return true
	}
	return strings.Contains(strings.ToLower(record.RequestID), search) ||
		strings.Contains(strings.ToLower(record.Recipe), search) ||
		strings.Contains(strings.ToLower(record.SessionID), search)
}

func hasMatchingCacheStatus(record routerreplay.RoutingRecord, cacheStatus string) bool {
	switch cacheStatus {
	case "cached":
		return record.FromCache
	case "streamed":
		return record.Streaming
	default:
		return true
	}
}

func doesModelMatch(record routerreplay.RoutingRecord, model string) bool {
	return record.SelectedModel == model || record.OriginalModel == model
}

func buildRouterReplayListPayload(
	records []routerreplay.RoutingRecord,
	query routerReplayListQuery,
) routerReplayListResponse {
	total := len(records)
	offset := query.offset
	if offset > total {
		offset = total
	}

	end := offset + query.limit
	if end > total {
		end = total
	}

	page := records[offset:end]
	if !query.showDetails {
		summarized := make([]routerreplay.RoutingRecord, len(page))
		for i := range page {
			summarized[i] = routerreplay.ListSummaryRecord(page[i])
		}
		page = summarized
	}
	payload := routerReplayListResponse{
		Object:  "router_replay.list",
		Count:   len(page),
		Total:   total,
		Limit:   query.limit,
		Offset:  offset,
		HasMore: end < total,
		Data:    page,
	}
	if payload.HasMore {
		nextOffset := end
		payload.NextOffset = &nextOffset
	}
	return payload
}
