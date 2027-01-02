import { describe, expect, it } from 'vitest'

import { InsightsRequestError } from './insightsPageApi'
import type { InsightsRecord, InsightsTrajectory } from './insightsPageTypes'
import {
  beginRecordRead,
  finishRecordRead,
  initialRecordReads,
  settleRecordRead,
  settleRecordReviews,
  settleRecordTrajectory,
  type RecordRead,
} from './insightsRecordReads'

const record = (id: string): InsightsRecord =>
  ({
    id,
    timestamp: '2026-12-31T10:00:00Z',
    turn_index: 0,
    decision_tier: 0,
    decision_priority: 0,
    signals: {},
  }) as InsightsRecord

const trajectory: InsightsTrajectory = {
  object: 'router_replay.trajectory',
  session_id: 'session-a',
  record_count: 1,
  turn_count: 1,
  messages: [],
  routes: [],
}

const read = (number: number): RecordRead => ({ recordId: 'record-a', number })

describe('request detail reads', () => {
  it('keeps a successful snapshot while a newer read is loading', () => {
    const first = read(1)
    const loaded = settleRecordRead(beginRecordRead(initialRecordReads('record-a'), first), first, {
      record: record('record-a'),
    })
    const refresh = read(2)
    const refreshing = beginRecordRead({ ...loaded, error: 'previous refresh failed' }, refresh)

    expect(refreshing.record?.id).toBe('record-a')
    expect(refreshing.loading).toBe(true)
    expect(refreshing.error).toBeNull()
  })

  it('ignores an older read that settles after the newest response', () => {
    const older = read(1)
    const newer = read(2)
    let state = beginRecordRead(initialRecordReads('record-a'), older)
    state = beginRecordRead(state, newer)
    state = settleRecordRead(state, newer, { record: record('newer') })
    state = settleRecordRead(state, older, { record: record('older') })
    state = settleRecordRead(state, older, { error: new Error('old failure') })

    expect(state.record?.id).toBe('newer')
    expect(state.read).toBe(2)
  })

  it('keeps the last record for transient refresh failures', () => {
    const first = read(1)
    let loaded = settleRecordRead(beginRecordRead(initialRecordReads('record-a'), first), first, {
      record: record('record-a'),
    })
    loaded = settleRecordTrajectory(loaded, first, { trajectory })
    loaded = settleRecordReviews(loaded, first, { reviews: [], truncated: false })
    const refresh = read(2)
    const failed = settleRecordRead(beginRecordRead(loaded, refresh), refresh, {
      error: new InsightsRequestError('insight record', 503, 'Service Unavailable'),
    })

    expect(failed.record?.id).toBe('record-a')
    expect(failed.trajectory).toBe(trajectory)
    expect(failed.sessionReviews).toEqual({ reviews: [], truncated: false })
    expect(failed.error).toBe('Failed to fetch insight record: 503 Service Unavailable')
    expect(failed.unavailable).toBeUndefined()
    expect(failed.loading).toBe(false)
  })

  it.each([401, 403, 404])('clears an unauthorized or missing record after HTTP %i', (status) => {
    const first = read(1)
    const loaded = settleRecordRead(beginRecordRead(initialRecordReads('record-a'), first), first, {
      record: record('record-a'),
    })
    const refresh = read(2)
    const failed = settleRecordRead(beginRecordRead(loaded, refresh), refresh, {
      error: new InsightsRequestError('insight record', status, 'Denied'),
    })

    expect(failed.record).toBeNull()
    expect(failed.trajectory).toBeNull()
    expect(failed.notFound).toBe(status === 404)
    expect(failed.unavailable).toBe(
      status === 404 ? undefined : status === 401 || status === 403 ? 'forbidden' : undefined,
    )
  })

  it('keeps initial unavailable and not-found failures on their existing surfaces', () => {
    const first = read(1)
    const unavailable = settleRecordRead(
      beginRecordRead(initialRecordReads('record-a'), first),
      first,
      { error: new InsightsRequestError('insight record', 503, 'Service Unavailable') },
    )
    expect(unavailable.record).toBeNull()
    expect(unavailable.unavailable).toBe('router_unreachable')
    expect(unavailable.error).toBeNull()

    const missing = read(2)
    const notFound = settleRecordRead(beginRecordRead(unavailable, missing), missing, {
      error: new InsightsRequestError('insight record', 404, 'Not Found'),
    })
    expect(notFound.record).toBeNull()
    expect(notFound.notFound).toBe(true)
  })

  it('ignores stale trajectory, review and loading completions', () => {
    const older = read(1)
    const newer = read(2)
    let state = beginRecordRead(initialRecordReads('record-a'), older)
    state = beginRecordRead(state, newer)
    state = settleRecordRead(state, newer, { record: record('record-a') })
    state = settleRecordTrajectory(state, older, { trajectory })
    state = settleRecordReviews(state, older, { reviews: [], truncated: false })
    state = finishRecordRead(state, older)

    expect(state.trajectory).toBeNull()
    expect(state.sessionReviews).toBeUndefined()
    expect(state.loading).toBe(true)
  })
})
