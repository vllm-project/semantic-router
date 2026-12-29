export function formatMinutesSeconds(seconds: number): string {
  const rounded = Math.round(seconds)
  return `${Math.floor(rounded / 60)}m ${rounded % 60}s`
}

export function formatDateTime(value?: string | null, fallback = '-'): string {
  if (!value) return fallback

  const timestamp = Date.parse(value)
  if (Number.isNaN(timestamp)) return fallback
  return new Date(timestamp).toLocaleString()
}

// A recorded duration in seconds to the millisecond, such as 1.489s.
export const formatSeconds = (ms: number): string =>
  Number.isFinite(ms) && ms >= 0 ? `${(ms / 1_000).toFixed(3)}s` : 'Not recorded'

export function formatDurationBetween(start?: string | null, end?: string | null): string {
  if (!start) return '-'
  const startTime = Date.parse(start)
  const endTime = end ? Date.parse(end) : Date.now()
  if (Number.isNaN(startTime) || Number.isNaN(endTime)) return '-'

  const durationMs = Math.max(0, endTime - startTime)
  if (durationMs < 1_000) return `${durationMs}ms`
  if (durationMs < 60_000) return `${(durationMs / 1_000).toFixed(1)}s`
  if (durationMs < 3_600_000) {
    return `${Math.floor(durationMs / 60_000)}m ${Math.floor((durationMs % 60_000) / 1_000)}s`
  }
  return `${Math.floor(durationMs / 3_600_000)}h ${Math.floor((durationMs % 3_600_000) / 60_000)}m`
}

export function localTimeTicks(start: number, end: number, stepMs: number): number[] {
  const minute = 60_000
  const daily = stepMs >= 24 * 60 * minute
  const cursor = new Date(start)
  if (daily) cursor.setHours(0, 0, 0, 0)
  else cursor.setUTCSeconds(0, 0)
  const ticks: number[] = []
  while (cursor.getTime() <= end) {
    const localMinutes = cursor.getHours() * 60 + cursor.getMinutes()
    if (cursor.getTime() >= start && (daily || (localMinutes * minute) % stepMs === 0)) {
      ticks.push(cursor.getTime())
    }
    // Calendar days follow local midnight. Elapsed minutes include both sides of a clock change.
    if (daily) cursor.setDate(cursor.getDate() + 1)
    else cursor.setTime(cursor.getTime() + minute)
  }
  return ticks
}
