package promptcompression

import (
	"cmp"
	"slices"
)

// orderedProduct reproduces the original sentence-order sums when rounding
// can change convergence or the budget decision. Sentences with identical weights
// for shared terms can use the same row before removing the diagonal.
// This compatibility path trades time (potentially quadratic in n for
// fixed sentence lengths) for the original selection, with linear space.
func (sc *postingScratch) orderedProduct(n int) func(dst, v []float64) {
	rows, order := sc.orderedRows(n)
	buf := make([]float64, n)
	// iterate requests the degree vector first. The original scorer
	// summed each side of the diagonal separately for this product.
	degrees := true
	return func(dst, v []float64) {
		prev := -1
		for _, i := range order {
			if prev < 0 || !slices.Equal(rows[i], rows[prev]) {
				clear(buf)
				for _, t := range rows[i] {
					for _, e := range sc.postings[sc.offsets[t.termID]:sc.offsets[t.termID+1]] {
						buf[e.sentIdx] += t.weight * e.weight
					}
				}
				prev = i
			}
			var sum float64
			if degrees {
				var upper float64
				for _, w := range buf[:i] {
					sum += w
				}
				for _, w := range buf[i+1:] {
					upper += w
				}
				sum += upper
			} else {
				for j, w := range buf[:i] {
					sum += w * v[j]
				}
				for j := i + 1; j < n; j++ {
					sum += buf[j] * v[j]
				}
			}
			dst[i] = sum
		}
		degrees = false
	}
}

// orderedRows groups equal rows so only one cosine row needs to be live.
func (sc *postingScratch) orderedRows(n int) ([][]rawTermPosting, []int) {
	// Invert the posting lists back into rows ordered by term ID, without
	// singleton terms. The raw entries are no longer needed after indexing.
	rows := make([][]rawTermPosting, n)
	bounds := make([]int, n)
	for _, e := range sc.postings {
		bounds[e.sentIdx]++
	}
	entries := sc.entries
	for i, size := range bounds {
		rows[i] = entries[:0:size]
		entries = entries[size:]
	}
	for k, start := range sc.offsets[:len(sc.offsets)-1] {
		for _, e := range sc.postings[start:sc.offsets[k+1]] {
			i := e.sentIdx
			rows[i] = append(rows[i], rawTermPosting{termID: k, weight: e.weight})
		}
	}
	order := bounds
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(i, j int) int {
		return slices.CompareFunc(rows[i], rows[j], func(a, b rawTermPosting) int {
			if a.termID != b.termID {
				return a.termID - b.termID
			}
			return cmp.Compare(a.weight, b.weight)
		})
	})
	return rows, order
}
