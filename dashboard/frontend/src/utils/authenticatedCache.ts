import { clearDashboardObservations } from './dashboardObservationCache'

type CacheClearer = () => void

const clearers = new Set<CacheClearer>()
let generation = 0

export function registerAuthenticatedCache(clear: CacheClearer): () => void {
  clearers.add(clear)
  return () => clearers.delete(clear)
}

export function authenticatedCacheGeneration(): number {
  return generation
}

export function guardAuthenticatedCache<T>(
  response: Promise<T>,
  requestGeneration = authenticatedCacheGeneration(),
): Promise<T> {
  return response.then((value) => {
    if (requestGeneration !== generation) {
      throw new DOMException('The authenticated cache was cleared.', 'AbortError')
    }
    return value
  })
}

export function clearAuthenticatedCaches(): void {
  generation += 1
  for (const clear of [...clearers]) clear()
  clearDashboardObservations()
}
