import { Check, ChevronDown, Layers, Search } from 'lucide-react'
import React from 'react'

import {
  HighlightedText,
  Popover,
  PopoverContent,
  PopoverTrigger,
  cn,
  scrollToRow,
  virtualWindow,
} from '../ui'
import {
  HEADER_HEIGHT,
  nextOptionRow,
  recipeMatchRanges,
  recipeRows,
  type RecipeOption,
} from './recipePickerSupport'

const LIST_HEIGHT = 360
const OPTION_HEIGHT = 50
const SINGLE_LINE_HEIGHT = 34
const PAGE_STEP = 8

export interface RecipePickerProps {
  options: readonly RecipeOption[]
  value: string
  onChange: (id: string) => void
  /** Ids of recent choices, most recent first; listed above the groups while the search is empty. */
  recent?: readonly string[]
  label?: string
  /** Repeat the label inside the trigger; off where a visible heading already names the control. */
  showLabel?: boolean
  size?: 'sm' | 'default'
  className?: string
  disabled?: boolean
}

/**
 * Searchable recipe picker for configs with thousands of recipes: type to filter by name or public model, arrows and
 * Enter to choose. Only the rows in view are drawn, so the list costs the same at any length.
 */
export default function RecipePicker({
  options,
  value,
  onChange,
  recent,
  label = 'Recipe',
  showLabel = true,
  size = 'default',
  className,
  disabled = false,
}: RecipePickerProps) {
  const [open, setOpen] = React.useState(false)
  const [query, setQuery] = React.useState('')
  const [active, setActive] = React.useState(-1)
  const [scrollTop, setScrollTop] = React.useState(0)
  const list = React.useRef<HTMLDivElement>(null)
  const baseId = React.useId()
  const listId = `${baseId}-list`
  const optionId = (index: number) => `${baseId}-option-${index}`

  const selected = options.find((option) => option.id === value) ?? options[0]
  const rows = React.useMemo(
    () => (open ? recipeRows(options, { query, recent }) : []),
    [open, options, query, recent],
  )
  const heights = React.useMemo(
    () =>
      rows.map((row) =>
        row.kind === 'header'
          ? HEADER_HEIGHT
          : row.option.detail
            ? OPTION_HEIGHT
            : SINGLE_LINE_HEIGHT,
      ),
    [rows],
  )
  const view = virtualWindow(heights, scrollTop, LIST_HEIGHT, 6)
  const viewport = Math.min(LIST_HEIGHT, view.total)
  const matches = rows.reduce(
    (count, row) => count + (row.kind === 'option' && row.group !== 'recent' ? 1 : 0),
    0,
  )

  const scrollTo = React.useCallback((top: number) => {
    if (list.current) list.current.scrollTop = top
    setScrollTop(top)
  }, [])

  // On opening and on each search, start from the current recipe or the best match.
  React.useLayoutEffect(() => {
    if (!open) return
    const current = rows.findIndex(
      (row) => row.kind === 'option' && row.group !== 'recent' && row.option.id === value,
    )
    const start = query.trim() || current < 0 ? nextOptionRow(rows, -1, 1) : current
    setActive(start)
    const { offsets } = virtualWindow(heights, 0, LIST_HEIGHT)
    const centred =
      start >= 0 ? Math.max(0, offsets[start] - LIST_HEIGHT / 2 + heights[start] / 2) : 0
    scrollTo(query.trim() ? 0 : centred)
    // Rows change with the search; the highlight follows them, not the other way round.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, rows])

  const move = (index: number) => {
    if (index < 0) return
    setActive(index)
    const next = scrollToRow(view, heights, index, scrollTop, LIST_HEIGHT)
    if (next !== scrollTop) scrollTo(next)
  }

  const choose = (option: RecipeOption) => {
    setOpen(false)
    if (option.id !== value) onChange(option.id)
  }

  const onKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (event.key === 'ArrowDown') move(nextOptionRow(rows, active, 1))
    else if (event.key === 'ArrowUp') move(nextOptionRow(rows, active, -1))
    else if (event.key === 'PageDown') move(nextOptionRow(rows, active, 1, PAGE_STEP))
    else if (event.key === 'PageUp') move(nextOptionRow(rows, active, -1, PAGE_STEP))
    else if (event.key === 'Enter') {
      const row = rows[active]
      if (row?.kind === 'option') choose(row.option)
    } else return
    event.preventDefault()
  }

  if (!selected) return null

  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next)
        if (!next) setQuery('')
      }}
    >
      <PopoverTrigger asChild disabled={disabled}>
        <button
          type="button"
          role="combobox"
          aria-label={label}
          aria-haspopup="listbox"
          aria-expanded={open}
          title={selected.title ?? selected.label}
          data-slot="select-trigger"
          className={cn(
            'flex min-w-[200px] max-w-[22rem] items-center justify-between gap-2 whitespace-nowrap rounded-md border border-input bg-surface px-3 text-[13px] shadow-xs outline-none transition-[border-color,box-shadow]',
            'hover:border-border-strong focus-visible:border-ring focus-visible:ring-[3px] focus-visible:ring-ring/40 disabled:cursor-not-allowed disabled:opacity-50 [&_svg]:pointer-events-none [&_svg]:shrink-0',
            size === 'sm' ? 'h-8' : 'h-9',
            className,
          )}
        >
          <Layers className="size-4 text-chart-1" aria-hidden="true" />
          {showLabel ? <span className="shrink-0 text-subtle-foreground">{label}</span> : null}
          <span className="min-w-0 flex-1 truncate text-left font-medium text-foreground">
            <span className={cn(selected.mono && 'font-mono text-[12.5px]')}>{selected.label}</span>
          </span>
          <ChevronDown className="size-4 text-subtle-foreground" aria-hidden="true" />
        </button>
      </PopoverTrigger>
      <PopoverContent
        align="start"
        className="w-[min(28rem,calc(100vw-2rem))] p-0"
        data-slot="recipe-picker"
      >
        <div className="flex items-center gap-2 border-b border-border px-3">
          <Search className="size-4 shrink-0 text-subtle-foreground" aria-hidden="true" />
          <input
            role="combobox"
            aria-label={`Search ${label.toLowerCase()}s`}
            aria-expanded="true"
            aria-controls={listId}
            aria-autocomplete="list"
            aria-activedescendant={active >= 0 ? optionId(active) : undefined}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={onKeyDown}
            placeholder={`Search ${options.length.toLocaleString()} ${label.toLowerCase()}s`}
            className="h-10 min-w-0 flex-1 bg-transparent text-[13px] outline-none placeholder:text-subtle-foreground"
            spellCheck={false}
            autoComplete="off"
          />
          <span className="shrink-0 text-xs tabular text-subtle-foreground" aria-live="polite">
            {query.trim() ? `${matches.toLocaleString()} found` : ''}
          </span>
        </div>
        {rows.length ? (
          <div
            ref={list}
            id={listId}
            role="listbox"
            aria-label={label}
            className="overflow-y-auto overscroll-contain p-1"
            style={{ height: viewport + 8 }}
            onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)}
          >
            <div className="relative" style={{ height: view.total }}>
              {rows.slice(view.start, view.end).map((row, offset) => {
                const index = view.start + offset
                const style = { top: view.offsets[index], height: heights[index] }
                if (row.kind === 'header') {
                  return (
                    <div
                      key={row.key}
                      role="presentation"
                      className="absolute inset-x-0 flex items-end justify-between px-2 pb-1 text-[11px] font-medium uppercase tracking-wide text-subtle-foreground"
                      style={style}
                    >
                      <span>{row.label}</span>
                      <span className="tabular">{row.count.toLocaleString()}</span>
                    </div>
                  )
                }
                const { option } = row
                const isSelected = option.id === value
                return (
                  <div
                    key={row.key}
                    id={optionId(index)}
                    role="option"
                    tabIndex={-1}
                    aria-selected={isSelected}
                    data-active={index === active || undefined}
                    title={option.title ?? option.label}
                    className={cn(
                      'absolute inset-x-0 flex cursor-pointer items-start gap-2 rounded-md px-2 py-1.5',
                      index === active && 'bg-accent text-accent-foreground',
                    )}
                    style={style}
                    onMouseMove={() => index !== active && setActive(index)}
                    onClick={() => choose(option)}
                    onKeyDown={(event) => event.key === 'Enter' && choose(option)}
                  >
                    <Check
                      className={cn(
                        'mt-0.5 size-3.5 shrink-0 text-primary',
                        !isSelected && 'invisible',
                      )}
                      aria-hidden="true"
                    />
                    <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                      <span
                        className={cn(
                          'truncate text-[13px] font-medium text-foreground',
                          option.mono && 'font-mono text-[12.5px]',
                        )}
                      >
                        <HighlightedText
                          text={option.label}
                          ranges={recipeMatchRanges(option.label, query)}
                        />
                      </span>
                      {option.detail ? (
                        <span className="truncate text-xs text-muted-foreground">
                          {option.detail}
                        </span>
                      ) : null}
                    </span>
                  </div>
                )
              })}
            </div>
          </div>
        ) : (
          <p className="px-3 py-8 text-center text-[13px] text-muted-foreground">
            No {label.toLowerCase()} matches “{query.trim()}”.
          </p>
        )}
        <div className="flex items-center justify-between gap-3 border-t border-border px-3 py-1.5 text-[11px] text-subtle-foreground">
          <span>↑ ↓ to move · Enter to choose · Esc to close</span>
          <span className="tabular">{options.length.toLocaleString()} in all</span>
        </div>
      </PopoverContent>
    </Popover>
  )
}
