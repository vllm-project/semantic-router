/**
 * Windowing for long lists whose row heights are known up front: only the rows in view, plus a margin, are drawn.
 * Pure, so a list of any length costs the same to scroll and is easy to test.
 */

/** Each row's top offset, and the list's total height, from its row heights. */
export function rowOffsets(heights: readonly number[]): { offsets: number[]; total: number } {
  const offsets = new Array<number>(heights.length)
  let total = 0
  for (let index = 0; index < heights.length; index += 1) {
    offsets[index] = total
    total += heights[index]
  }
  return { offsets, total }
}

/** The first row whose bottom edge is below `y` (binary search over the offsets). */
function rowAt(offsets: readonly number[], heights: readonly number[], y: number): number {
  let low = 0
  let high = offsets.length - 1
  while (low < high) {
    const middle = (low + high) >> 1
    if (offsets[middle] + heights[middle] <= y) low = middle + 1
    else high = middle
  }
  return low
}

export interface VirtualWindow {
  /** First row to draw. */
  start: number
  /** One past the last row to draw. */
  end: number
  offsets: number[]
  total: number
}

/** The rows to draw for a viewport scrolled to `scrollTop`, with `overscan` extra rows on each side. */
export function virtualWindow(
  heights: readonly number[],
  scrollTop: number,
  viewportHeight: number,
  overscan = 4,
): VirtualWindow {
  const { offsets, total } = rowOffsets(heights)
  if (heights.length === 0) return { start: 0, end: 0, offsets, total }
  const first = rowAt(offsets, heights, Math.max(0, scrollTop))
  const last = rowAt(offsets, heights, Math.max(0, scrollTop + viewportHeight - 1))
  return {
    start: Math.max(0, first - overscan),
    end: Math.min(heights.length, last + 1 + overscan),
    offsets,
    total,
  }
}

/** The scroll position that brings row `index` fully into a viewport, or the current one if it already is. */
export function scrollToRow(
  window: Pick<VirtualWindow, 'offsets'>,
  heights: readonly number[],
  index: number,
  scrollTop: number,
  viewportHeight: number,
): number {
  const top = window.offsets[index] ?? 0
  const bottom = top + (heights[index] ?? 0)
  if (top < scrollTop) return top
  if (bottom > scrollTop + viewportHeight) return bottom - viewportHeight
  return scrollTop
}
