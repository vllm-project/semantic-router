import * as React from 'react'

import type { PagerProps } from './pager'

export const PAGE_SIZE_OPTIONS = [25, 50, 100]
/** Page sizes for card grids of one, two or three columns, so pages end on a full row. */
export const GRID_PAGE_SIZE_OPTIONS = [24, 48, 96]

/** One page of a list, clamped so a shrinking list never shows an empty page. */
export function pageOf<T>(items: readonly T[], page: number, pageSize: number) {
  const total = items.length
  const totalPages = Math.max(1, Math.ceil(total / pageSize))
  const current = Math.min(Math.max(1, page), totalPages)
  const start = total === 0 ? 0 : (current - 1) * pageSize
  const end = Math.min(total, start + pageSize)
  return { page: current, totalPages, total, start, end, items: items.slice(start, end) }
}

/**
 * Client-side pagination for a list that is already loaded. The page returns to the first one when `resetKey`
 * (a search, a filter, a sort) or the page size changes.
 */
export function usePagination<T>(
  items: readonly T[],
  {
    pageSizeOptions = PAGE_SIZE_OPTIONS,
    pageSize: initialPageSize = pageSizeOptions[0],
    resetKey,
  }: { pageSize?: number; pageSizeOptions?: number[]; resetKey?: unknown } = {},
) {
  const [page, setPage] = React.useState(1)
  const [pageSize, setPageSize] = React.useState(initialPageSize)
  const [lastKey, setLastKey] = React.useState(resetKey)
  if (lastKey !== resetKey) {
    setLastKey(resetKey)
    setPage(1)
  }
  const view = pageOf(items, page, pageSize)
  return {
    ...view,
    setPage,
    pageSize,
    setPageSize: (next: number) => {
      setPageSize(next)
      setPage(1)
    },
    /** Props for `<Pager>`, with the list's plural noun. */
    pagerProps: (itemLabel: string): PagerProps => ({
      itemLabel,
      page: view.page,
      totalPages: view.totalPages,
      total: view.total,
      start: view.start,
      end: view.end,
      onPageChange: setPage,
      pageSize,
      pageSizeOptions,
      onPageSizeChange: (next: number) => {
        setPageSize(next)
        setPage(1)
      },
    }),
  }
}
