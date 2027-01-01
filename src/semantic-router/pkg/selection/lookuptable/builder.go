/*
Copyright 2025 vLLM Semantic Router.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package lookuptable

import (
	"fmt"
	"sort"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// emaAlpha is the EMA smoothing factor, matching session telemetry (alpha = 0.2).
const emaAlpha = 0.2

// sessionWindowDuration is the maximum gap between consecutive records in the
// same Decision group that are still considered part of the same session.
// Records separated by more than this duration start a new pseudo-session.
const sessionWindowDuration = 30 * time.Minute

type handoffTransition struct {
	recipeScope string
	fromModel   string
	toModel     string
}

func (t handoffTransition) lookupKey() Key {
	return ScopedHandoffPenaltyKey(t.recipeScope, t.fromModel, t.toModel)
}

type handoffAccumulator struct {
	ema         float64
	sampleCount int
}

func (a *handoffAccumulator) observe(delta float64) {
	if a.sampleCount == 0 {
		a.ema = delta
	} else {
		a.ema = emaAlpha*delta + (1-emaAlpha)*a.ema
	}
	a.sampleCount++
}

// Builder derives lookup table entries from router replay records.
//
// It is batch-oriented: call PopulateFromRecords with a slice of historical
// records and it writes derived entries to the underlying LookupTableStorage.
// It does not perform online / real-time updates.
type Builder struct {
	storage LookupTableStorage
}

// NewBuilder creates a Builder that writes derived entries into storage.
func NewBuilder(storage LookupTableStorage) *Builder {
	return &Builder{storage: storage}
}

// PopulateFromRecords scans the given replay records and derives lookup table
// entries for all three table types.
//
// Derivation logic:
//
//   - quality_gap: group records by Category (task family). For each category,
//     compute the average ConfidenceScore per SelectedModel. The quality gap from
//     model A to model B is avgScore(B) - avgScore(A). Only pairs where both
//     models have at least one record are emitted.
//
//   - handoff_penalty: detect model switches between consecutive records within
//     the same pseudo-session. Sessions are formed by grouping records that share
//     the same Decision name and whose timestamps are within sessionWindowDuration
//     (30 min) of each other. For each (fromModel → toModel) switch, accumulate
//     cost delta samples and aggregate using EMA (alpha = 0.2). Records that lack
//     ActualCost on either side are skipped to avoid biasing the EMA toward zero.
//
//   - remaining_turn_prior: for each Category, estimate the average total user
//     turns per session and the remaining turns among sessions that reached each
//     turn. Sessions are grouped by session id and agent scope when those ids
//     exist; otherwise the Decision+time-window grouping is used. Tool-loop
//     requests do not count as extra turns.
//
// Config-override entries (Source == SourceConfigOverride) already present in
// storage are not overwritten.
func (b *Builder) PopulateFromRecords(records []store.Record) error {
	if len(records) == 0 {
		return nil
	}

	window := aggregationWindow(records)
	batch := make(map[Key]Entry)

	b.deriveQualityGaps(records, batch, window)
	b.deriveHandoffPenalties(records, batch, window)
	b.deriveRemainingTurnPriors(records, batch, window)

	// Respect existing config overrides: skip keys already set that way.
	for k := range batch {
		if existing, ok := b.storage.Get(k); ok && existing.Source == SourceConfigOverride {
			delete(batch, k)
		}
	}

	for k, v := range batch {
		if err := b.storage.Set(k, v); err != nil {
			return err
		}
	}

	logging.ComponentEvent("selection", "lookuptable_populated", map[string]interface{}{
		"record_count": len(records),
		"entry_count":  len(batch),
	})
	return nil
}

// deriveQualityGaps populates quality_gap entries from per-category model scores.
func (b *Builder) deriveQualityGaps(records []store.Record, batch map[Key]Entry, window string) {
	// category → model → (sum of confidence scores, count)
	type scoreAcc struct {
		sum float64
		n   int
	}
	acc := make(map[string]map[string]*scoreAcc) // category → model → acc

	for _, r := range records {
		if r.Category == "" || r.SelectedModel == "" || r.ConfidenceScore == 0 {
			continue
		}
		category := config.RoutingNamespaceKey(config.RecipeName(r.Recipe), r.Category)
		if _, ok := acc[category]; !ok {
			acc[category] = make(map[string]*scoreAcc)
		}
		if _, ok := acc[category][r.SelectedModel]; !ok {
			acc[category][r.SelectedModel] = &scoreAcc{}
		}
		acc[category][r.SelectedModel].sum += r.ConfidenceScore
		acc[category][r.SelectedModel].n++
	}

	for category, models := range acc {
		// Compute averages.
		avgs := make(map[string]float64, len(models))
		counts := make(map[string]int, len(models))
		for model, a := range models {
			avgs[model] = a.sum / float64(a.n)
			counts[model] = a.n
		}

		// Emit quality gap for every ordered pair (current, candidate).
		modelList := sortedKeys(avgs)
		for _, current := range modelList {
			for _, candidate := range modelList {
				if current == candidate {
					continue
				}
				gap := avgs[candidate] - avgs[current]
				key := QualityGapKey(category, current, candidate)
				batch[key] = Entry{
					Value:             gap,
					Source:            SourceReplayDerived,
					UpdatedAt:         time.Now(),
					SampleCount:       counts[current] + counts[candidate],
					AggregationWindow: window,
				}
			}
		}
	}
}

// groupIntoSessions groups records into pseudo-sessions using Decision name and
// a time-window heuristic: records with the same Decision are sorted by
// timestamp, then split into sessions whenever consecutive records are more than
// sessionWindowDuration apart. This is more semantically stable than a RequestID
// prefix because it does not depend on external ID conventions.
func groupIntoSessions(records []store.Record) [][]store.Record {
	// Group by Decision first.
	byDecision := make(map[string][]store.Record)
	for _, r := range records {
		decision := config.RoutingDecisionKey(config.RecipeName(r.Recipe), r.Decision)
		byDecision[decision] = append(byDecision[decision], r)
	}

	var sessions [][]store.Record
	for _, recs := range byDecision {
		// Sort chronologically within each Decision group.
		sort.Slice(recs, func(i, j int) bool {
			return recs[i].Timestamp.Before(recs[j].Timestamp)
		})

		// Split into windows: a new session starts when the gap between
		// consecutive records exceeds sessionWindowDuration.
		start := 0
		for i := 1; i < len(recs); i++ {
			if recs[i].Timestamp.Sub(recs[i-1].Timestamp) > sessionWindowDuration {
				sessions = append(sessions, recs[start:i])
				start = i
			}
		}
		sessions = append(sessions, recs[start:])
	}
	return sessions
}

// deriveHandoffPenalties detects model switches within pseudo-sessions and
// computes the associated cost delta via EMA.
func (b *Builder) deriveHandoffPenalties(records []store.Record, batch map[Key]Entry, window string) {
	accumulators := accumulateHandoffPenalties(groupIntoSessions(records))
	updatedAt := time.Now()
	for transition, accumulator := range accumulators {
		batch[transition.lookupKey()] = Entry{
			Value:             accumulator.ema,
			Source:            SourceReplayDerived,
			UpdatedAt:         updatedAt,
			SampleCount:       accumulator.sampleCount,
			AggregationWindow: window,
		}
	}
}

func accumulateHandoffPenalties(sessions [][]store.Record) map[handoffTransition]*handoffAccumulator {
	accumulators := make(map[handoffTransition]*handoffAccumulator)
	for _, records := range sessions {
		accumulateSessionHandoffs(records, accumulators)
	}
	return accumulators
}

func accumulateSessionHandoffs(
	records []store.Record,
	accumulators map[handoffTransition]*handoffAccumulator,
) {
	for index := 1; index < len(records); index++ {
		transition, delta, ok := handoffSample(records[index-1], records[index])
		if !ok {
			continue
		}
		accumulator := accumulators[transition]
		if accumulator == nil {
			accumulator = &handoffAccumulator{}
			accumulators[transition] = accumulator
		}
		accumulator.observe(delta)
	}
}

func handoffSample(previous, current store.Record) (handoffTransition, float64, bool) {
	if previous.SelectedModel == "" || current.SelectedModel == "" || previous.SelectedModel == current.SelectedModel {
		return handoffTransition{}, 0, false
	}
	// Unknown costs must not bias the EMA toward zero.
	delta, ok := costDelta(previous, current)
	if !ok {
		return handoffTransition{}, 0, false
	}
	return handoffTransition{
		recipeScope: handoffRecipeScope(previous.Recipe),
		fromModel:   previous.SelectedModel,
		toModel:     current.SelectedModel,
	}, delta, true
}

func handoffRecipeScope(recipe string) string {
	if recipe == string(config.DefaultRecipeName) {
		return ""
	}
	return recipe
}

// deriveRemainingTurnPriors estimates user-turn length for each category.
//
// The category key stores the average total user turns. Turn keys store the
// mean remaining turns among sessions that reached that turn. Tool-loop
// requests stay inside the same turn. Short finished sessions therefore do
// not pull down the remaining-turn forecast of a task that is already long.
func (b *Builder) deriveRemainingTurnPriors(records []store.Record, batch map[Key]Entry, window string) {
	sessions := groupForecastSessions(records)

	categoryLengths := make(map[string][]int)
	remainingAtTurn := make(map[string]map[int][]int)
	for _, recs := range sessions {
		seen := make(map[string]bool)
		for _, r := range recs {
			if r.Category != "" {
				seen[config.RoutingNamespaceKey(config.RecipeName(r.Recipe), r.Category)] = true
			}
		}
		turns := sessionUserTurns(recs)
		if turns < 1 {
			continue
		}
		for cat := range seen {
			categoryLengths[cat] = append(categoryLengths[cat], turns)
			if remainingAtTurn[cat] == nil {
				remainingAtTurn[cat] = make(map[int][]int)
			}
			for turn := 0; turn < turns; turn++ {
				remainingAtTurn[cat][turn] = append(remainingAtTurn[cat][turn], turns-(turn+1))
			}
		}
	}

	now := time.Now()
	for category, lengths := range categoryLengths {
		if len(lengths) == 0 {
			continue
		}
		sum := 0
		for _, l := range lengths {
			sum += l
		}
		batch[RemainingTurnPriorKey(category)] = Entry{
			Value:             float64(sum) / float64(len(lengths)),
			Source:            SourceReplayDerived,
			UpdatedAt:         now,
			SampleCount:       len(lengths),
			AggregationWindow: window,
		}
		for turn, remainings := range remainingAtTurn[category] {
			if len(remainings) == 0 {
				continue
			}
			remainSum := 0
			for _, remain := range remainings {
				remainSum += remain
			}
			batch[RemainingTurnPriorAtTurnKey(category, turn)] = Entry{
				Value:             float64(remainSum) / float64(len(remainings)),
				Source:            SourceReplayDerived,
				UpdatedAt:         now,
				SampleCount:       len(remainings),
				AggregationWindow: window,
			}
		}
	}
}

func groupForecastSessions(records []store.Record) [][]store.Record {
	grouped := make(map[string][]store.Record)
	var unlabeled []store.Record
	for _, record := range records {
		key := forecastSessionKey(record)
		if key == "" {
			unlabeled = append(unlabeled, record)
			continue
		}
		grouped[key] = append(grouped[key], record)
	}
	sessions := make([][]store.Record, 0, len(grouped))
	for _, recs := range grouped {
		sessions = append(sessions, recs)
	}
	if len(unlabeled) > 0 {
		sessions = append(sessions, groupIntoSessions(unlabeled)...)
	}
	return sessions
}

func forecastSessionKey(record store.Record) string {
	if record.SessionID == "" {
		return ""
	}
	scope := "main"
	if record.Agent != nil && record.Agent.ID != "" && record.Agent.ID != record.SessionID {
		scope = "subagent:" + record.Agent.ID
	} else if record.ThreadID != "" && record.ThreadID != record.SessionID {
		scope = "subagent:" + record.ThreadID
	}
	return record.SessionID + "|" + scope
}

func sessionUserTurns(records []store.Record) int {
	turns := make(map[int]struct{})
	maxTurn := 0
	userKind := 0
	toolKind := 0
	for _, record := range records {
		turns[record.TurnIndex] = struct{}{}
		if record.TurnIndex > maxTurn {
			maxTurn = record.TurnIndex
		}
		switch record.TurnKind {
		case "tool", "tool_result", "tool_call":
			toolKind++
		default:
			if record.TurnKind != "" {
				userKind++
			}
		}
	}
	if maxTurn > 0 || len(turns) > 1 {
		return len(turns)
	}
	if userKind > 0 {
		return userKind
	}
	if toolKind > 0 && toolKind == len(records) {
		return 1
	}
	return len(records)
}

// costDelta computes the cost difference between two records.
// Returns (delta, true) when both records have cost data, or (0, false) when
// either record is missing cost data. Callers should skip the (0, false) case
// to avoid biasing the EMA toward zero for unknown costs.
func costDelta(prev, cur store.Record) (float64, bool) {
	if prev.ActualCost == nil || cur.ActualCost == nil {
		return 0, false
	}
	return *cur.ActualCost - *prev.ActualCost, true
}

// aggregationWindow computes a human-readable duration string (e.g. "7d", "3h")
// representing the time span between the earliest and latest record timestamps.
// Returns "" if fewer than 2 records have non-zero timestamps.
func aggregationWindow(records []store.Record) string {
	var earliest, latest time.Time
	for _, r := range records {
		if r.Timestamp.IsZero() {
			continue
		}
		if earliest.IsZero() || r.Timestamp.Before(earliest) {
			earliest = r.Timestamp
		}
		if latest.IsZero() || r.Timestamp.After(latest) {
			latest = r.Timestamp
		}
	}
	if earliest.IsZero() || latest.IsZero() {
		return ""
	}
	d := latest.Sub(earliest)
	if d < time.Minute {
		return ""
	}
	if d >= 24*time.Hour {
		days := int(d.Hours() / 24)
		return fmt.Sprintf("%dd", days)
	}
	return fmt.Sprintf("%dh", int(d.Hours()))
}

// sortedKeys returns the sorted keys of a string→float64 map.
func sortedKeys(m map[string]float64) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
