import { describe, expect, it } from 'vitest'

import { rowOffsets, scrollToRow, virtualWindow } from './virtual-window'

const heights = Array.from({ length: 10_000 }, (_, index) => (index % 10 === 0 ? 28 : 50))

describe('virtualWindow', () => {
  it('lays rows out from their heights', () => {
    expect(rowOffsets([28, 50, 50])).toEqual({ offsets: [0, 28, 78], total: 128 })
  })

  it('draws only the rows in view, with overscan, at any scroll position', () => {
    const top = virtualWindow(heights, 0, 360, 2)
    expect(top.start).toBe(0)
    expect(top.end).toBeLessThan(14)

    const middle = virtualWindow(heights, 250_000, 360, 2)
    expect(middle.end - middle.start).toBeLessThan(14)
    expect(middle.offsets[middle.start]).toBeLessThanOrEqual(250_000)
    expect(middle.offsets[middle.end - 1] + heights[middle.end - 1]).toBeGreaterThanOrEqual(250_360)

    const bottom = virtualWindow(heights, middle.total, 360, 2)
    expect(bottom.end).toBe(heights.length)
  })

  it('handles an empty list', () => {
    expect(virtualWindow([], 0, 360)).toEqual({ start: 0, end: 0, offsets: [], total: 0 })
  })

  it('scrolls the least needed to bring a row into view', () => {
    const view = virtualWindow(heights, 0, 360)
    expect(scrollToRow(view, heights, 1, 0, 360)).toBe(0)
    expect(scrollToRow(view, heights, 20, 0, 360)).toBe(view.offsets[20] + heights[20] - 360)
    expect(scrollToRow(view, heights, 3, 1000, 360)).toBe(view.offsets[3])
  })
})
