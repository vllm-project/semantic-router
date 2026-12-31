import { describe, expect, it } from 'vitest'

import { createLatestRequest, isAbortError } from './latestRequest'

describe('createLatestRequest', () => {
  it('aborts and marks an earlier request stale when a newer request starts', () => {
    const requests = createLatestRequest()
    const first = requests.start()
    const second = requests.start()

    expect(first.signal.aborted).toBe(true)
    expect(first.isCurrent()).toBe(false)
    expect(second.signal.aborted).toBe(false)
    expect(second.isCurrent()).toBe(true)
  })

  it('keeps the active controller after a stale finish so abort still cancels it', () => {
    const requests = createLatestRequest()
    const first = requests.start()
    const second = requests.start()

    first.finish()
    expect(second.signal.aborted).toBe(false)
    expect(second.isCurrent()).toBe(true)

    requests.abort()
    expect(second.signal.aborted).toBe(true)
    expect(second.isCurrent()).toBe(false)
  })

  it('clears the active controller on current finish without aborting it later', () => {
    const requests = createLatestRequest()
    const first = requests.start()

    first.finish()
    first.finish()
    expect(first.signal.aborted).toBe(false)
    expect(first.isCurrent()).toBe(true)

    requests.abort()
    expect(first.signal.aborted).toBe(false)
    expect(first.isCurrent()).toBe(false)
  })

  it('updates tracker state before firing synchronous abort listeners', () => {
    const requests = createLatestRequest()
    const first = requests.start()
    let wasCurrentDuringAbort: boolean | undefined

    first.signal.addEventListener('abort', () => {
      wasCurrentDuringAbort = first.isCurrent()
    })

    const second = requests.start()
    expect(wasCurrentDuringAbort).toBe(false)

    let replacement: ReturnType<typeof requests.start> | undefined
    second.signal.addEventListener('abort', () => {
      replacement = requests.start()
    })

    requests.abort()
    expect(replacement?.signal.aborted).toBe(false)
    expect(replacement?.isCurrent()).toBe(true)

    requests.abort()
    expect(replacement?.signal.aborted).toBe(true)
    expect(replacement?.isCurrent()).toBe(false)
  })

  it('keeps separate tracker instances isolated', () => {
    const firstTracker = createLatestRequest()
    const secondTracker = createLatestRequest()
    const firstA = firstTracker.start()
    const secondA = secondTracker.start()

    firstTracker.start()
    firstTracker.abort()
    expect(firstA.signal.aborted).toBe(true)
    expect(secondA.signal.aborted).toBe(false)
    expect(secondA.isCurrent()).toBe(true)

    const firstB = firstTracker.start()
    secondTracker.start()
    secondTracker.abort()
    expect(secondA.signal.aborted).toBe(true)
    expect(firstB.signal.aborted).toBe(false)
    expect(firstB.isCurrent()).toBe(true)
  })
})

describe('isAbortError', () => {
  it('matches AbortError DOMExceptions and Errors only', () => {
    expect(isAbortError(new DOMException('stale', 'AbortError'))).toBe(true)
    expect(isAbortError(Object.assign(new Error('aborted'), { name: 'AbortError' }))).toBe(true)
    expect(isAbortError(new DOMException('denied', 'NotAllowedError'))).toBe(false)
    expect(isAbortError(new Error('network failed'))).toBe(false)
    expect(isAbortError({ name: 'AbortError' })).toBe(false)
    expect(isAbortError('AbortError')).toBe(false)
    expect(isAbortError(null)).toBe(false)
    expect(isAbortError(undefined)).toBe(false)
  })
})
