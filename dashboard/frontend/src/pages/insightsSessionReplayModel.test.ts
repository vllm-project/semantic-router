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
    ])
    expect(requestKindOf({ request_kind: 'session_title' })).toBe('side')
    expect(requestKindOf({ request_class: 'auxiliary' })).toBe('side')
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

  it('uses stage times once the Router records them', () => {
    const record = records.get(requests[0].recordId) as ReplayRecord
    const timed: ReplayRecord = {
      ...record,
      route_diagnostics: {
        ...record.route_diagnostics,
        stage_timings: {
          stages: [
            { stage: 'signals', start_ms: 1.2, duration_ms: 412.5 },
            { stage: 'upstream', start_ms: 420, duration_ms: 5900, ttfb_ms: 812 },
          ],
          skipped_rules: { approach_cue: 'not_needed' },
        },
      },
    }
    const stages = buildStages(timed, stageContext(REPLAY_SESSION, requests, records, 0))
    expect(stages.signals).toMatchObject({ ms: 412.5, clock: 'stage', timing: 'recorded' })
    expect(stages.upstream).toMatchObject({ ms: 5900, clock: 'stage' })
    expect(stages.upstream.detail.ttfbMs).toBe(812)
    expect(
      stages.signals.detail.questions.find((one) => one.rule === 'approach_cue'),
    ).toMatchObject({
      state: 'skipped',
      reason: 'not_needed',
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
