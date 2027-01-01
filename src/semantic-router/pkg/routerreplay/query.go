package routerreplay

import (
	"context"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// QueryPage uses backend pagination when available. The boolean distinguishes
// unsupported queries from failures; callers must not turn a failure into an
// empty successful response.
func (r *Recorder) QueryPage(ctx context.Context, filters store.QueryFilters, limit, offset int, details bool) (store.RecordPage, bool, error) {
	reader, ok := r.storage.(store.QueryReader)
	if !ok {
		return store.RecordPage{}, false, nil
	}
	ctx, cancel := r.replayReadContext(ctx)
	defer cancel()
	page, err := reader.QueryPage(ctx, filters, limit, offset, details)
	return page, true, err
}

// QueryRun reads an agent run's records without their captured bodies when
// the store can; the boolean is false when it cannot, and the caller reads the
// full records instead.
func (r *Recorder) QueryRun(ctx context.Context, filters store.QueryFilters) ([]store.Record, bool, error) {
	reader, ok := r.storage.(store.RunReader)
	if !ok {
		return nil, false, nil
	}
	ctx, cancel := r.replayReadContext(ctx)
	defer cancel()
	records, err := reader.QueryRun(ctx, filters)
	return records, true, err
}

// ScanMetadata visits the retained records without their captured bodies.
// Database backends visit only the records the filters select; bounded stores
// visit every record, so callers still apply the filters themselves.
func (r *Recorder) ScanMetadata(ctx context.Context, filters store.QueryFilters, visit func(RoutingRecord) error) error {
	ctx, cancel := r.replayReadContext(ctx)
	defer cancel()
	if reader, ok := r.storage.(store.QueryReader); ok {
		return reader.ScanMetadata(ctx, filters, visit)
	}
	records, err := r.storage.List(ctx)
	if err != nil {
		return err
	}
	for _, record := range records {
		if err := visit(record); err != nil {
			return err
		}
	}
	return nil
}

// ScanRoutingMemory visits what the routing-memory views read of the records
// the filters select: a store that can reads only that, any other is scanned
// as ScanMetadata scans it.
func (r *Recorder) ScanRoutingMemory(ctx context.Context, filters store.QueryFilters, visit func(RoutingRecord) error) error {
	reader, ok := r.storage.(store.RoutingMemoryReader)
	if !ok {
		return r.ScanMetadata(ctx, filters, visit)
	}
	ctx, cancel := r.replayReadContext(ctx)
	defer cancel()
	return reader.ScanRoutingMemory(ctx, filters, visit)
}

// ScanRunList visits what the agent runs list reads of the records the filters
// select: a store that can leaves out what it doesn't read, any other is
// scanned as ScanMetadata scans it.
func (r *Recorder) ScanRunList(ctx context.Context, filters store.QueryFilters, visit func(RoutingRecord) error) error {
	reader, ok := r.storage.(store.RunListReader)
	if !ok {
		return r.ScanMetadata(ctx, filters, visit)
	}
	ctx, cancel := r.replayReadContext(ctx)
	defer cancel()
	return reader.ScanRunList(ctx, filters, visit)
}

// RecordPrompts reads the prompts of the records with these ids: only the
// prompts from a store that can, else each whole record. An id that names no
// record is left out.
func (r *Recorder) RecordPrompts(ctx context.Context, ids []string) (map[string]string, error) {
	ctx, cancel := r.replayReadContext(ctx)
	defer cancel()
	if reader, ok := r.storage.(store.RunListReader); ok {
		return reader.RecordPrompts(ctx, ids)
	}
	prompts := make(map[string]string, len(ids))
	for _, id := range ids {
		record, found, err := r.storage.Get(ctx, id)
		if err != nil {
			return nil, err
		}
		if found {
			prompts[id] = record.Prompt
		}
	}
	return prompts, nil
}

// SessionIDs lists the sessions of the records the filters select when the
// store can; the boolean is false when it cannot, and the caller scans.
func (r *Recorder) SessionIDs(ctx context.Context, filters store.QueryFilters) ([]string, bool, error) {
	reader, ok := r.storage.(store.RoutingMemoryReader)
	if !ok {
		return nil, false, nil
	}
	ctx, cancel := r.replayReadContext(ctx)
	defer cancel()
	ids, err := reader.SessionIDs(ctx, filters)
	return ids, true, err
}

// ScanFilterOptions visits the values the replay filters offer, from every
// retained record, when ScanMetadata with these filters would not visit every
// record. It reports false, visiting nothing, when that scan already does.
func (r *Recorder) ScanFilterOptions(ctx context.Context, filters store.QueryFilters, visit func(RoutingRecord) error) (bool, error) {
	reader, ok := r.storage.(store.QueryReader)
	if !ok || filters == (store.QueryFilters{}) {
		return false, nil
	}
	ctx, cancel := r.replayReadContext(ctx)
	defer cancel()
	return true, reader.ScanFilterOptions(ctx, visit)
}

// GetRecordWithError preserves storage failures for management API readers.
func (r *Recorder) GetRecordWithError(id string) (RoutingRecord, bool, error) {
	return r.getRecord(id)
}
