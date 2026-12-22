package dynamo

import (
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/runtimemetrics"
)

type observations struct {
	rows            []runtimemetrics.Rank
	booked, prefill int
	complete        bool
}

// Join by worker ID first. A DP rank belongs to one worker, not a replica.
func (p *pool) diagnostics(workers rankMetrics) (observations, error) {
	obs := observations{complete: len(p.ids) > 0}
	for _, id := range p.ids {
		if len(workers[id]) == 0 {
			obs.complete = false
		}
		for dp, r := range workers[id] {
			row := runtimemetrics.Rank{TargetID: id + "/" + strconv.FormatUint(dp, 10), DPRank: &dp}
			if r.decode == nil || r.prefill == nil {
				obs.complete = false
			} else {
				if *r.prefill > math.MaxInt-obs.booked || *r.decode > math.MaxInt-obs.booked-*r.prefill {
					return observations{}, errInvalidMetrics
				}
				count := *r.decode + *r.prefill
				obs.booked += count
				obs.prefill += *r.prefill
				booked := uint64(count)
				row.RouterInFlightRequests = &booked
			}
			if r.blocks != nil {
				setBlockUsage(&row, *r.blocks, p.values[totalBlocks], p.values[blockSize])
			}
			obs.rows = append(obs.rows, row)
		}
	}
	slices.SortFunc(obs.rows, func(a, b runtimemetrics.Rank) int { return strings.Compare(a.TargetID, b.TargetID) })
	return obs, nil
}

// Use the same bounded block count for the ratio and both token estimates.
func setBlockUsage(row *runtimemetrics.Rank, used, total, size int) {
	row.CapacitySource = "dynamo_frontend_blocks"
	if total > 0 {
		used = min(used, total)
		usage := float64(used) / float64(total)
		row.KVUsageRatio = &usage
		row.CapacityTokens = blockTokens(total, size)
		row.HeadroomTokens = blockTokens(total-used, size)
	}
	row.EstimatedUsedTokens = blockTokens(used, size)
}

func blockTokens(blocks, size int) *uint64 {
	if blocks < 0 || size <= 0 || uint64(blocks) > math.MaxUint64/uint64(size) {
		return nil
	}
	n := uint64(blocks) * uint64(size)
	return &n
}
