import { describe, expect, it } from 'vitest'

import { leanReplayRecord } from './insightsSessionReplayData'
import { REPLAY_CALLS, REPLAY_RECORDS, REPLAY_SESSION } from './insightsSessionReplayFixtures'
import {
  STAGE_IDS,
  buildRequests,
  buildStages,
  requestKindOf,
  stageContext,
  type ReplayStages,
} from './insightsSessionReplayModel'
import type { ReplayRecord } from './insightsSessionReplayTypes'

const records = new Map(
  REPLAY_RECORDS.map((raw) => {
    const record = leanReplayRecord(raw) as ReplayRecord
    return [record.id, record]
  }),
)
const requests = buildRequests(REPLAY_CALLS)
const stagesAt = (index: number, from = records): ReplayStages =>
  buildStages(
    from.get(requests[index].recordId),
    stageContext(REPLAY_SESSION, requests, from, index),
  )

describe('session replay requests', () => {
  it('orders the calls in time and tells instructions from tool turns and side calls', () => {
    expect(requests.map((request) => request.kind)).toEqual([
      'instruction',
      'tool',
      'tool',
      'instruction',
      'tool',
      'instruction',
      'tool',
      'side',
      'instruction',
      'tool',
      'instruction',
      'side',
    ])
    expect(requestKindOf({ request_kind: 'session_title' })).toBe('side')
    expect(requestKindOf({ request_class: 'auxiliary' })).toBe('side')
    expect(requestKindOf({ request_class: 'recovery' })).toBe('side')
    expect(requestKindOf({})).toBe('instruction')
  })
})

describe('the stages of an instruction', () => {
  it('reads the session, the questions, the decision and the fresh gate of a first instruction', () => {
    const stages = stagesAt(0)
    expect(STAGE_IDS.map((id) => stages[id].state)).toEqual(Array(8).fill('ran'))
    expect(stages.memory.detail.identity.source).toBe('harness')
    expect(stages.memory.detail.identity.header).toBe('x-claude-code-session-id')
    const questions = stages.signals.detail.questions
    expect(questions.map((one) => one.rule)).toEqual([
      'complexity',
      'continuity',
      'feedback',
      'pace',
      'role',
      'task_type',
    ])
    expect(questions.every((one) => one.state === 'answered')).toBe(true)
    expect(questions.find((one) => one.rule === 'continuity')?.top).toEqual({ key: 'new', p: 0.97 })
    expect(stages.signals.headline).toBe('6 answered')
    expect(stages.decision.headline).toBe('start')
    expect(stages.decision.detail.strategy).toBe('priority')
    expect(stages.policy.detail.gate?.pass).toBe(true)
    expect(stages.policy.facts.find((fact) => fact.label === 'Fresh gate')?.value).toBe(
      'observe · pass · score 1.25 vs 0.8015',
    )
    expect(stages.update.detail.segmentMove).toBe('opened')
    expect(stages.update.headline).toBe('segment 1 · opened')
  })

  it('shows a held tool turn skipping its signals, held on its instruction’s route', () => {
    const stages = stagesAt(1)
    expect(stages.signals.state).toBe('skipped')
    expect(stages.signals.headline).toBe('held tool turn')
    expect(stages.decision.headline).toBe('held · start')
    expect(stages.policy.tone).toBe('accent')
    expect(stages.policy.headline).toBe('hard lock · active tool loop')
    expect(stages.update.headline).toBe('tool results counted')
  })

  it('scores a re-ask, switches up, and serves it by failover after a 500', () => {
    const stages = stagesAt(5)
    expect(stages.signals.detail.keywords).toEqual(['cue-reask'])
    expect(stages.signals.detail.evidence?.retry).toBe(true)
    expect(stages.policy.headline).toBe('apply · model up')
    expect(stages.policy.detail.actions.map((action) => action.action)).toEqual([
      'model_up',
      'next_model',
      'effort_up',
      'keep',
    ])
    expect(stages.policy.tone).toBe('positive')
    expect(stages.selection.detail.model).toBe('Claude-Sonnet-5-5')
    expect(stages.selection.detail.switched).toBe(true)
    expect(stages.selection.detail.effort).toBeUndefined()
    expect(stages.upstream.tone).toBe('warning')
    expect(stages.upstream.headline).toBe('2 attempts · served by Kimi-K3.1-Pro')
    expect(stages.upstream.detail.attempts.map((one) => [one.status, one.served])).toEqual([
      [500, false],
      [200, true],
    ])
    expect(stages.upstream.ms).toBe(9331)
    expect(stages.upstream.clock).toBe('attempts')
    expect(stages.upstream.detail.avoided).toEqual([
      { vendor: 'anthropic', until: expect.any(Number), status: 500 },
    ])
    expect(stages.update.detail.failedOver).toBe(true)
    expect(stages.update.detail.segmentMove).toBe('continued')
    expect(stages.update.detail.served).toEqual({ model: 'Kimi-K3.1-Pro', effort: 'medium' })
  })

  it('marks every question a timed-out decision call left, and the answers falling back', () => {
    const stages = stagesAt(8)
    expect(stages.signals.detail.questions.every((one) => one.state === 'timeout')).toBe(true)
    expect(stages.signals.tone).toBe('warning')
    expect(stages.signals.headline).toBe('6 timed out')
    expect(stages.signals.detail.fallbackCause).toBe('unavailable')
    expect(stages.update.detail.segmentMove).toBe('opened')
  })

  it('reads a return to an earlier task as a return to its segment', () => {
    const stages = stagesAt(10)
    expect(stages.update.detail.segmentMove).toBe('returned')
    expect(stages.policy.detail.chosen).toBe('keep')
    expect(stages.update.detail.warm.map((one) => one.model)).toEqual(['Claude-Haiku-5-5'])
  })

  it('reads the upstream time end to end when no fallback chain or stage time was recorded', () => {
    const stages = stagesAt(0)
    expect(stages.upstream.clock).toBe('end_to_end')
    expect(stages.upstream.ms).toBe(6420)
    expect(stages.signals.timing).toBe('nominal')
  })

  it('uses stage times once the Router records them, the upstream call split at its first byte', () => {
    const record = records.get(requests[0].recordId) as ReplayRecord
    // policy's sample: the record's timestamp is taken after routing
    const timed: ReplayRecord = {
      ...record,
      route_diagnostics: {
        ...record.route_diagnostics,
        stage_timings: {
          memory_load: { start_ms: -37.47, duration_ms: 0.001, outcome: 'miss' },
          signals: { start_ms: -37.464, duration_ms: 0.2 },
          decision: { start_ms: -37.259, duration_ms: 0.023 },
          selection: { start_ms: -37.223, duration_ms: 36.461 },
          session_policy: { start_ms: -0.756, duration_ms: 0.003 },
          upstream: {
            start_ms: 0.477,
            duration_ms: 1915,
            first_byte_ms: 1336,
            first_token_ms: 1402,
          },
          memory_update: { start_ms: 1916, duration_ms: 0.025, outcome: 'stored' },
        },
        skipped_questions: { approach_cue: 'not_needed', hard: 'no_input' },
      },
    }
    const stages = buildStages(timed, stageContext(REPLAY_SESSION, requests, records, 0))
    expect(stages.signals).toMatchObject({
      ms: 0.2,
      startMs: -37.464,
      clock: 'stage',
      timing: 'recorded',
    })
    expect(stages.policy).toMatchObject({ ms: 0.003, timing: 'recorded' })
    expect(stages.upstream).toMatchObject({ ms: 1336 - 0.477, clock: 'first_byte', startMs: 0.477 })
    expect(stages.response).toMatchObject({
      ms: 0.477 + 1915 - 1336,
      clock: 'receiving',
      startMs: 1336,
    })
    expect(stages.upstream.detail.ttfbMs).toBeCloseTo(1335.523)
    expect(stages.upstream.detail.ttftMs).toBeCloseTo(1401.523)
    expect(stages.memory.detail.read).toBe('miss')
    expect(stages.memory.facts).toContainEqual({ label: 'Memory read', value: 'miss' })
    expect(stages.update.detail.write).toBe('stored')
    const skipped = stages.signals.detail.questions.filter((one) => one.state === 'skipped')
    expect(skipped.map((one) => [one.rule, one.reason])).toEqual([
      ['approach_cue', 'not_needed'],
      ['hard', 'no_input'],
    ])
    expect(stages.signals.headline).toBe('6 answered · 2 not asked')
  })

  it('reads the failover anchor and the same-model retry from the fallback audit', () => {
    const record = records.get(requests[5].recordId) as ReplayRecord
    const execution = JSON.stringify({
      selected_model: 'Kimi-K3.1-Pro',
      final_status: 'succeeded',
      attempts: [
        { ordinal: 1, model: 'Claude-Sonnet-5-5', publisher: 'anthropic', status_code: 500 },
        { ordinal: 2, model: 'Claude-Sonnet-5-5', publisher: 'anthropic', status_code: 500 },
        { ordinal: 3, model: 'Kimi-K3.1-Pro', publisher: 'moonshot', status_code: 200 },
      ],
    })
    const anchored: ReplayRecord = {
      ...record,
      outcomes: [
        {
          source: 'fallback',
          target: 'request',
          verdict: 'completed',
          metadata: {
            execution_record: execution,
            retry_same_model: 'true',
            anchor_model: 'Claude-Sonnet-5-5',
            anchor_effort: 'medium',
            served_by_fallback: 'Kimi-K3.1-Pro',
          },
        },
      ],
    }
    const stages = buildStages(anchored, stageContext(REPLAY_SESSION, requests, records, 5))
    expect(stages.upstream.detail.attempts.map((one) => [one.publisher, one.retry])).toEqual([
      ['anthropic', false],
      ['anthropic', true],
      ['moonshot', false],
    ])
    expect(stages.upstream.detail.anchor).toEqual({ model: 'Claude-Sonnet-5-5', effort: 'medium' })
    expect(stages.update.facts).toContainEqual({
      label: 'Anchor for the next instruction',
      value: 'Claude-Sonnet-5-5 · medium',
      mono: true,
    })
  })

  it('hides the session policy a viewer may not read, and says so', () => {
    const record = records.get(requests[5].recordId) as ReplayRecord
    const redacted: ReplayRecord = { ...record, session_policy: {} }
    const stages = buildStages(redacted, stageContext(REPLAY_SESSION, requests, records, 5))
    expect(stages.policy.state).toBe('hidden')
    expect(stages.policy.headline).toBe('hidden for your role')
    expect(stages.memory.state).toBe('hidden')
  })

  it('skips the upstream call and the selection of a cache hit', () => {
    const record = records.get(requests[0].recordId) as ReplayRecord
    const cached: ReplayRecord = {
      ...record,
      from_cache: true,
      selected_model: undefined,
      route_diagnostics: {},
    }
    const stages = buildStages(cached, stageContext(REPLAY_SESSION, requests, records, 0))
    expect(stages.upstream.state).toBe('skipped')
    expect(stages.upstream.headline).toBe('cache hit')
    expect(stages.selection.state).toBe('skipped')
  })

  it('reads every stage as not recorded before its record loads', () => {
    const stages = stagesAt(3, new Map())
    expect(STAGE_IDS.every((id) => stages[id].state === 'unrecorded')).toBe(true)
  })
})

describe('no text reaches the replay', () => {
  it('keeps prompts, bodies, names, tool payloads, reviews and provider replies out', () => {
    const canary = 'PRIVATE-CANARY-7731'
    const raw = {
      ...REPLAY_RECORDS[5],
      prompt: canary,
      request_body: canary,
      response_body: canary,
      session_name: canary,
      tool_definitions: canary,
      hallucination_spans: [canary],
      hallucination_span_details: [{ text: canary }],
      review: { action: { summary: canary } },
      tool_trace: { steps: [{ type: 'tool_call', text: canary, arguments: canary }] },
      route_diagnostics: {
        ...(REPLAY_RECORDS[5].route_diagnostics as object),
        selection_reasoning: canary,
        annotations: { note: canary },
      },
      outcomes: [
        {
          source: 'fallback',
          target: 'request',
          verdict: 'completed',
          reason: canary,
          target_ref: canary,
          metadata: {
            note: canary,
            execution_record: JSON.stringify({
              selected_model: 'Kimi-K3.1-Pro',
              final_status: 'succeeded',
              attempts: [
                { ordinal: 1, model: 'Claude-Sonnet-5-5', status_code: 500, error: canary },
              ],
            }),
          },
        },
        { source: 'user', target: 'model', verdict: 'failed', reason: canary },
      ],
    }
    const record = leanReplayRecord(raw) as ReplayRecord
    expect(JSON.stringify(record)).not.toContain(canary)
    const stages = buildStages(record, stageContext(REPLAY_SESSION, requests, records, 5))
    expect(JSON.stringify(stages)).not.toContain(canary)
    expect(stages.upstream.detail.attempts[0].status).toBe(500)
  })
})
