import { describe, expect, it } from 'vitest'

import {
  RECORD_PAGE,
  leanReplayRecord,
  pageOffsetFor,
  runRecordOrder,
} from './insightsSessionReplayData'
import { REPLAY_CALLS, REPLAY_RECORDS } from './insightsSessionReplayFixtures'
import type { ReplayRecord } from './insightsSessionReplayTypes'
import type { RunCall } from './insightsRunTypes'
import {
  STRIP_WINDOW,
  modelPalette,
  pipelineLayout,
  pointAlong,
  segmentTrack,
  stripLanes,
  stripWindowStart,
} from './insightsSessionReplayVisuals'
import { buildRequests } from './insightsSessionReplayModel'

const call = (record_id: string, timestamp: string, fields: Partial<RunCall> = {}): RunCall => ({
  record_id,
  agent: 'main',
  timestamp,
  duration_ms: 1,
  lifecycle_state: 'completed',
  ...fields,
})

describe('lean records', () => {
  it('keeps the labels and numbers the replay reads', () => {
    const record = leanReplayRecord(REPLAY_RECORDS[5])
    expect(record?.decision).toBe('deeper')
    expect(record?.session_policy?.utility?.chosen).toBe('model_up')
    expect(record?.signals.keyword).toEqual(['cue-reask'])
    expect(
      JSON.parse(record?.outcomes?.[0].metadata?.execution_record ?? '{}').attempts,
    ).toHaveLength(2)
  })

  it('drops a record without an id or time', () => {
    expect(leanReplayRecord({ decision: 'x' })).toBeUndefined()
    expect(leanReplayRecord(null)).toBeUndefined()
  })
})

describe('record pages', () => {
  it('orders a run’s calls and their Looper hops as the list API does, oldest first', () => {
    const calls = [
      call('b', '2026-12-13T10:00:02Z', { hops: [call('h', '2026-12-13T10:00:03Z')] }),
      call('a', '2026-12-13T10:00:01Z'),
    ]
    expect(runRecordOrder(calls)).toEqual(['a', 'b', 'h'])
  })

  it('finds the newest-first page that holds a record', () => {
    expect(pageOffsetFor(249, 250)).toBe(0)
    expect(pageOffsetFor(150, 250)).toBe(0)
    expect(pageOffsetFor(149, 250)).toBe(RECORD_PAGE)
    expect(pageOffsetFor(0, 250)).toBe(2 * RECORD_PAGE)
  })
})

describe('replay layout', () => {
  it('puts the stations on one line when the card is wide, on two rows when narrow', () => {
    const wide = pipelineLayout(1200)
    expect(new Set(wide.stations.map(([, y]) => y)).size).toBe(1)
    expect(wide.edges).toHaveLength(9)
    const narrow = pipelineLayout(700)
    expect(new Set(narrow.stations.map(([, y]) => y)).size).toBe(2)
    expect(narrow.stations[4][0]).toBeCloseTo(narrow.stations[3][0])
    expect(narrow.edges[4]).toHaveLength(4)
  })

  it('walks a polyline by its length', () => {
    const line = [
      [0, 0],
      [10, 0],
      [10, 10],
    ] as const
    expect(pointAlong([...line], 0)).toEqual([0, 0])
    expect(pointAlong([...line], 0.5)).toEqual([10, 0])
    expect(pointAlong([...line], 0.75)).toEqual([10, 5])
    expect(pointAlong([...line], 1)).toEqual([10, 10])
  })

  it('follows the routing memory’s task segments, a tool turn in its instruction’s', () => {
    const requests = buildRequests(REPLAY_CALLS)
    const records = new Map(
      REPLAY_RECORDS.map((raw) => {
        const record = leanReplayRecord(raw) as ReplayRecord
        return [record.id, record]
      }),
    )
    expect(segmentTrack(requests, records)).toEqual([
      { segment: 1, move: 'opened' },
      { segment: 1 },
      { segment: 1 },
      {},
      {},
      { segment: 1, move: 'continued' },
      { segment: 1 },
      { segment: 1 },
      { segment: 2, move: 'opened' },
      { segment: 2 },
      { segment: 1, move: 'returned' },
    ])
    expect(segmentTrack(requests, new Map())).toEqual(requests.map(() => ({})))
  })

  it('colours models in first use, lanes agents with the main one first, and windows a long session', () => {
    const requests = buildRequests([
      call('1', '2026-12-13T10:00:01Z', { agent: 'subagent 1', model: 'b' }),
      call('2', '2026-12-13T10:00:02Z', { model: 'a' }),
      call('3', '2026-12-13T10:00:03Z', { model: 'b' }),
    ])
    expect([...modelPalette(requests).keys()]).toEqual(['b', 'a'])
    expect(stripLanes(requests).labels).toEqual(['Main agent', 'Subagent 1'])
    expect(stripWindowStart(5, 100)).toBe(0)
    expect(stripWindowStart(900, 1000)).toBe(1000 - STRIP_WINDOW)
    expect(stripWindowStart(500, 1000)).toBe(500 - STRIP_WINDOW / 2)
  })
})
