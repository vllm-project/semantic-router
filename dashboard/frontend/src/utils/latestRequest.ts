type LatestRequest = {
  signal: AbortSignal
  isCurrent: () => boolean
  /** Releases the controller without invalidating the latest result. */
  finish: () => void
}

type LatestRequestTracker = {
  start: () => LatestRequest
  abort: () => void
}

export const isAbortError = (error: unknown): boolean =>
  error instanceof DOMException
    ? error.name === 'AbortError'
    : error instanceof Error && error.name === 'AbortError'

export const createLatestRequest = (): LatestRequestTracker => {
  let sequence = 0
  let activeController: AbortController | null = null

  return {
    start() {
      const previous = activeController
      const controller = new AbortController()
      const requestSequence = ++sequence
      activeController = controller

      previous?.abort()

      return {
        signal: controller.signal,
        isCurrent: () => requestSequence === sequence,
        finish: () => {
          if (requestSequence === sequence) {
            activeController = null
          }
        },
      }
    },
    abort() {
      const previous = activeController
      sequence += 1
      activeController = null

      previous?.abort()
    },
  }
}
