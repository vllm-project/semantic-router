import { describe, expect, it } from 'vitest'

import type { RunCall } from './insightsRunTypes'
import {
  conversationKey,
  memoryLane,
  placeText,
  roleOf,
  stripLayout,
  windowLanes,
} from './insightsSessionReplayConversations'
import { leanReplayRecord } from './insightsSessionReplayData'
import { REPLAY_CALLS, REPLAY_RECORDS } from './insightsSessionReplayFixtures'
import { buildRequests } from './insightsSessionReplayModel'
import type { ReplayRecord } from './insightsSessionReplayTypes'

const records = new Map(
  REPLAY_RECORDS.map((raw) => {
    const record = leanReplayRecord(raw) as ReplayRecord
    return [record.id, record]
  }),
)

const call = (n: number, fields: Partial<RunCall> = {}): RunCall => ({
  record_id: `r${n}`,
  agent: 'main',
  timestamp: new Date(Date.UTC(2026, 11, 13, 10, 0, n)).toISOString(),
  duration_ms: 1,
  lifecycle_state: 'completed',
  ...fields,
})

const keyed = (n: number, conversation: Record<string, unknown> | undefined, fields = {}) =>
  ({
    id: `r${n}`,
    timestamp: '2026-12-13T10:00:00Z',
    signals: {},
    session_policy: conversation ? { identity: { conversation } } : undefined,
    ...fields,
  }) as unknown as ReplayRecord

describe('session replay conversations', () => {
  it('names each request’s role: instruction, tool turn, sub-agent or housekeeping', () => {
    const requests = buildRequests(REPLAY_CALLS)
    expect(requests.map(roleOf)).toEqual([
      'instruction',
      'tool',
      'tool',
      'subagent',
      'tool',
      'instruction',
      'tool',
      'housekeeping',
      'instruction',
      'tool',
      'instruction',
      'housekeeping',
    ])
  })

  it('keys a conversation on the Router’s hash, else an id the client sent, and marks a derived one', () => {
    expect(
      conversationKey(keyed(1, { source: 'message_hash', status: 'present', hash: 'a1' })),
    ).toEqual({ key: 'h:a1', source: 'derived' })
    expect(
      conversationKey(
        keyed(1, { source: 'header:x-codex-thread-id', status: 'present', hash: 'b2' }),
      ),
    ).toEqual({ key: 'h:b2', source: 'declared' })
    // Antigravity names its conversation in its system prompt, not a header.
    expect(conversationKey(keyed(1, { source: 'harness', status: 'present', hash: 'c3' }))).toEqual(
      { key: 'h:c3', source: 'declared' },
    )
    expect(conversationKey(keyed(1, undefined, { conversation_id: 'conv-7' }))).toEqual({
      key: 'c:conv-7',
      source: 'declared',
    })
    expect(conversationKey(keyed(1, undefined, { thread_id: 'th-1' }))?.key).toBe('t:th-1')
    expect(conversationKey(keyed(1, { source: 'header:', status: 'not_required' }))).toBeUndefined()
    expect(conversationKey(undefined)).toBeUndefined()
  })

  it('lays a session out by conversation: the main thread, a sub-agent’s, then housekeeping', () => {
    const requests = buildRequests(REPLAY_CALLS)
    const { lanes, marks } = stripLayout(requests, records)
    expect(
      lanes.map(({ label, detail, kind, source }) => ({ label, detail, kind, source })),
    ).toEqual([
      { label: 'Conversation 1', detail: 'main agent', kind: 'conversation', source: 'derived' },
      {
        label: 'Conversation 2',
        detail: 'Sub-agent 1 · Explore',
        kind: 'conversation',
        source: 'derived',
      },
      { label: 'Housekeeping', detail: 'session title', kind: 'housekeeping', source: undefined },
    ])
    expect(marks.map((mark) => mark.lane)).toEqual([0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 2])
    // instructions count turns in their conversation, and tool turns point at theirs
    expect(marks.map((mark) => mark.turn ?? null)).toEqual([
      1,
      null,
      null,
      1,
      null,
      2,
      null,
      null,
      3,
      null,
      4,
      null,
    ])
    expect(marks.map((mark) => mark.loopOf ?? null)).toEqual([
      null,
      0,
      0,
      null,
      3,
      null,
      5,
      null,
      null,
      8,
      null,
      null,
    ])
    expect(placeText(marks[2], marks)).toBe('Conversation 1, turn 1’s tool loop')
    expect(placeText(marks[7], marks)).toBe('Conversation 1, housekeeping')
    expect(placeText(marks[11], marks)).toBe('housekeeping')
  })

  it('lanes by agent until records load, then joins a loading request to its agent’s conversation', () => {
    const requests = buildRequests(REPLAY_CALLS)
    const none = stripLayout(requests, new Map())
    expect(none.lanes.map((lane) => lane.label)).toEqual(['Main agent', 'Sub-agent 1'])
    expect(none.marks.every((mark) => mark.source === 'agent')).toBe(true)

    const first = new Map([[requests[0].recordId, records.get(requests[0].recordId)!]])
    const some = stripLayout(requests, first)
    expect(some.lanes.map((lane) => lane.label)).toEqual(['Conversation 1', 'Sub-agent 1'])
    expect(some.marks[1]).toMatchObject({ lane: 0, conversation: 1, loopOf: 0 })
  })

  it('shares one lane among the conversations past the cap, and draws only the lanes in view', () => {
    const calls = [1, 2, 3, 4].map((n) => call(n))
    const many = new Map(
      calls.map((one, index) => [
        one.record_id,
        keyed(index + 1, { source: 'message_hash', status: 'present', hash: `c${index}` }),
      ]),
    )
    const layout = stripLayout(buildRequests(calls), many, 3)
    expect(layout.lanes.map((lane) => lane.label)).toEqual([
      'Conversation 1',
      'Conversation 2',
      '2 more',
    ])
    expect(layout.marks.map((mark) => [mark.lane, mark.conversation])).toEqual([
      [0, 1],
      [1, 2],
      [2, 3],
      [2, 4],
    ])
    const view = windowLanes(layout, 2, 4)
    expect(view.lanes.map((lane) => lane.label)).toEqual(['2 more'])
    expect(view.laneOf.get(2)).toBe(0)
  })

  it('says why the memory lane is empty: loading, hidden for the role, no policy, or unscored', () => {
    const requests = buildRequests([call(1), call(2)])
    expect(memoryLane(requests, new Map(), [])).toBe('loading')
    expect(memoryLane(requests, new Map([['r1', keyed(1, undefined)]]), [])).toBe('off')
    expect(
      memoryLane(
        requests,
        new Map([['r1', { ...keyed(1, undefined), session_policy: {} } as ReplayRecord]]),
        [],
      ),
    ).toBe('hidden')
    expect(
      memoryLane(requests, new Map([['r1', keyed(1, { status: 'present', hash: 'x' })]]), []),
    ).toBe('unscored')
    expect(memoryLane(requests, new Map(), [{ segment: 1 }])).toBe('segments')
  })
})
