/**
 * The recipes this browser chose last, most recent first, so a routing page opens on the recipe the user was working
 * on and the picker lists it under "Recent". Stored locally only; storage that is unavailable or full is ignored.
 */
const STORAGE_KEY = 'vsr.routing.recentRecipes'
const LIMIT = 5

export function readRecentRecipes(): string[] {
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? '[]')
    return Array.isArray(parsed)
      ? parsed.filter((id): id is string => typeof id === 'string').slice(0, LIMIT)
      : []
  } catch {
    return []
  }
}

/** Puts a recipe first in the recent list and returns the new list. */
export function rememberRecipe(
  id: string,
  current: readonly string[] = readRecentRecipes(),
): string[] {
  if (!id) return [...current]
  const next = [id, ...current.filter((existing) => existing !== id)].slice(0, LIMIT)
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
  } catch {
    // Private windows and full storage keep working without the memory.
  }
  return next
}

/** The most recent remembered recipe that still exists, for a page opened without one in its URL. */
export function lastExistingRecipe(
  recent: readonly string[],
  exists: (id: string) => boolean,
): string {
  return recent.find(exists) ?? ''
}
