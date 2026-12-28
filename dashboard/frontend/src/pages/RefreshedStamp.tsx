import { timeAgo, useNow } from './insightsDisplayFormat'

/**
 * When the answer's scan finished, for a read the Router serves from a scan it
 * refreshes in the background; nothing from a Router that scans per request.
 */
export function RefreshedStamp({ at }: { at?: string }) {
  const now = useNow(30_000)
  const time = at ? Date.parse(at) : Number.NaN
  if (!Number.isFinite(time)) return null
  return (
    <span
      className="whitespace-nowrap text-xs text-muted-foreground tabular-nums"
      title={`The Router's last scan finished at ${new Date(time).toLocaleString()}`}
      data-refreshed-at={at}
    >
      Refreshed {timeAgo(at ?? '', now)}
    </span>
  )
}
