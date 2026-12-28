// The time windows the session views read: the Requests page's Sessions tab
// and the Memory page. Each scans the sessions with records in its window, so
// they offer no all-time window, and open on the last day.

export type SessionWindow = '24h' | '7d' | '30d'

export const DEFAULT_SESSION_WINDOW: SessionWindow = '24h'

export const SESSION_WINDOW_MS: Record<SessionWindow, number> = {
  '24h': 86_400_000,
  '7d': 604_800_000,
  '30d': 2_592_000_000,
}

/** The windows a session view offers, shortest first. */
export const SESSION_WINDOWS: { value: SessionWindow; label: string }[] = [
  { value: '24h', label: '24h' },
  { value: '7d', label: '7d' },
  { value: '30d', label: '30d' },
]

/** A window as a sentence reads it: "in the last 24 hours". */
export const SESSION_WINDOW_TEXT: Record<SessionWindow, string> = {
  '24h': 'in the last 24 hours',
  '7d': 'in the last 7 days',
  '30d': 'in the last 30 days',
}

export function isSessionWindow(value: string | null): value is SessionWindow {
  return value === '24h' || value === '7d' || value === '30d'
}

/** The window a URL names, or the default for one that names none the views offer. */
export function readSessionWindow(value: string | null): SessionWindow {
  return isSessionWindow(value) ? value : DEFAULT_SESSION_WINDOW
}

// The Router's scan of a window can be a few minutes old, so a time this close
// to a window's edge reads the next one.
const EDGE_MS = 3_600_000

/** The shortest window that holds a time, or the longest for an older or unknown one. */
export function sessionWindowHolding(at: string, now = Date.now()): SessionWindow {
  const age = now - Date.parse(at)
  const holding = SESSION_WINDOWS.find(({ value }) => age + EDGE_MS <= SESSION_WINDOW_MS[value])
  return holding?.value ?? '30d'
}
