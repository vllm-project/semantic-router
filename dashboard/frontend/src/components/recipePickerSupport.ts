/** A recipe the picker offers: its name, a line of facts under it, and what search also matches. */
export interface RecipeOption {
  id: string
  label: string
  /** Facts under the name, such as "6 decisions · 6 signals · 2 public models". */
  detail?: string
  /** Hover text for the trigger and the option. */
  title?: string
  /** Also matched by search: public model names, a description. */
  keywords?: readonly string[]
  group: RecipeGroup
  /** Recipe names read best in the monospaced face; a scope such as "Default routing" does not. */
  mono?: boolean
}

export type RecipeGroup = 'default' | 'public' | 'internal'

export const RECIPE_GROUP_LABEL: Record<RecipeGroup | 'recent', string> = {
  recent: 'Recent',
  default: 'Default',
  public: 'With a public model',
  internal: 'Without a public model',
}

const GROUP_ORDER: RecipeGroup[] = ['default', 'public', 'internal']

export type RecipeRow =
  | { kind: 'header'; key: string; label: string; count: number }
  | { kind: 'option'; key: string; option: RecipeOption; group: RecipeGroup | 'recent' }

export const HEADER_HEIGHT = 28

const tokens = (query: string) => query.toLowerCase().split(/\s+/).filter(Boolean)

/** How well an option matches every word of a query: 0 a name prefix, 1 a name match, 2 elsewhere; -1 no match. */
export function recipeMatchRank(option: RecipeOption, query: string): number {
  const words = tokens(query)
  if (words.length === 0) return 0
  const label = option.label.toLowerCase()
  const rest = [option.detail ?? '', option.title ?? '', ...(option.keywords ?? [])]
    .join('\n')
    .toLowerCase()
  let rank = 0
  for (const word of words) {
    if (label.startsWith(word)) continue
    if (label.includes(word)) rank = Math.max(rank, 1)
    else if (rest.includes(word)) rank = 2
    else return -1
  }
  return rank
}

/** Where the query's words occur in a label, for highlighting. */
export function recipeMatchRanges(label: string, query: string): { start: number; end: number }[] {
  const lower = label.toLowerCase()
  const ranges: { start: number; end: number }[] = []
  for (const word of tokens(query)) {
    let from = lower.indexOf(word)
    while (from !== -1) {
      ranges.push({ start: from, end: from + word.length })
      from = lower.indexOf(word, from + word.length)
    }
  }
  return ranges
}

const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })

/**
 * The picker's rows: recent choices first (without a query), then each group with a header and its count. With a
 * query, options are filtered and ranked; names that start with it come first.
 */
export function recipeRows(
  options: readonly RecipeOption[],
  { query = '', recent = [] }: { query?: string; recent?: readonly string[] } = {},
): RecipeRow[] {
  const ranked = options
    .map((option) => ({ option, rank: recipeMatchRank(option, query) }))
    .filter((entry) => entry.rank >= 0)
  const rows: RecipeRow[] = []
  if (!query.trim() && recent.length) {
    const byId = new Map(options.map((option) => [option.id, option]))
    const chosen = recent
      .map((id) => byId.get(id))
      .filter((option): option is RecipeOption => !!option)
    if (chosen.length) {
      rows.push({
        kind: 'header',
        key: 'h:recent',
        label: RECIPE_GROUP_LABEL.recent,
        count: chosen.length,
      })
      for (const option of chosen)
        rows.push({ kind: 'option', key: `recent:${option.id}`, option, group: 'recent' })
    }
  }
  for (const group of GROUP_ORDER) {
    const members = ranked
      .filter((entry) => entry.option.group === group)
      .sort(
        (a, b) =>
          (query.trim() ? a.rank - b.rank : 0) || collator.compare(a.option.label, b.option.label),
      )
    if (!members.length) continue
    rows.push({
      kind: 'header',
      key: `h:${group}`,
      label: RECIPE_GROUP_LABEL[group],
      count: members.length,
    })
    for (const { option } of members) rows.push({ kind: 'option', key: option.id, option, group })
  }
  return rows
}

/** Index of the next option row from `from` in `direction`, wrapping at the ends; -1 when there is none. */
export function nextOptionRow(
  rows: readonly RecipeRow[],
  from: number,
  direction: 1 | -1,
  step = 1,
): number {
  const options = rows
    .map((row, index) => (row.kind === 'option' ? index : -1))
    .filter((index) => index >= 0)
  if (!options.length) return -1
  const at = options.indexOf(from)
  if (at === -1) return direction === 1 ? options[0] : options[options.length - 1]
  const target = at + direction * step
  if (step > 1) return options[Math.min(options.length - 1, Math.max(0, target))]
  return options[(target + options.length) % options.length]
}
