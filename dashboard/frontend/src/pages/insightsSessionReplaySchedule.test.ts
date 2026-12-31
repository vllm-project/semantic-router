import { describe, expect, it } from 'vitest'

import type { ReplayStage, ReplayStages } from './insightsSessionReplayModel'
import { STAGE_IDS } from './insightsSessionReplayModel'
import {
  HOLD_MS,
  NOMINAL_MS,
  SKIP_MS,
  TRAVEL_MS,
  arriveAt,
  buildSchedule,
  dwellFor,
  phaseAt,
  settleAt,
  stageIndexAt,
  stepStage,
} from './insightsSessionReplaySchedule'

const stage = (fields: Partial<ReplayStage>): ReplayStage =>
  ({
    id: 'signals',
    state: 'ran',
    tone: 'neutral',
    headline: '',
    timing: 'nominal',
    facts: [],
    detail: {},
    ...fields,
  }) as ReplayStage

const stages = (overrides: Partial<Record<string, Partial<ReplayStage>>> = {}) =>
  Object.fromEntries(STAGE_IDS.map((id) => [id, stage({ id, ...overrides[id] })])) as ReplayStages

describe('dwell', () => {
  it('passes skipped stages through and paces unrecorded times evenly', () => {
    expect(dwellFor(stage({ state: 'skipped' }))).toBe(SKIP_MS)
    expect(dwellFor(stage({ state: 'hidden' }))).toBe(SKIP_MS)
    expect(dwellFor(stage({}))).toBe(NOMINAL_MS)
    expect(dwellFor(undefined)).toBe(NOMINAL_MS)
  })

  it('grows with the recorded time on a log scale, within bounds', () => {
    const at = (ms: number) => dwellFor(stage({ ms, timing: 'recorded' }))
    expect(at(0.2)).toBe(371)
    expect(at(0.2)).toBeLessThan(at(40))
    expect(at(40)).toBeLessThan(at(400))
    expect(at(400)).toBeLessThan(at(9_000))
    expect(at(10_000_000)).toBe(2600)
  })

  it('steps evenly under reduced motion', () => {
    expect(dwellFor(stage({ ms: 9_000 }), true)).toBe(dwellFor(stage({ ms: 1 }), true))
  })
})

describe('schedule', () => {
  const schedule = buildSchedule(stages({ upstream: { ms: 9331 }, decision: { state: 'skipped' } }))

  it('lays the stages end to end, travel then dwell, then the exit and a hold', () => {
    schedule.steps.forEach((step, index) => {
      expect(step.arrive - step.start).toBe(TRAVEL_MS)
      if (index) expect(step.start).toBe(schedule.steps[index - 1].end)
    })
    expect(schedule.steps[2].skipped).toBe(true)
    expect(schedule.duration).toBe(schedule.exit + TRAVEL_MS + HOLD_MS)
  })

  it('places the packet on its way, at a stage, or leaving', () => {
    expect(phaseAt(schedule, 0)).toEqual({ kind: 'travel', to: 0, progress: 0 })
    expect(phaseAt(schedule, arriveAt(schedule, 3))).toMatchObject({
      kind: 'dwell',
      at: 3,
      progress: 0,
    })
    expect(phaseAt(schedule, schedule.duration).kind).toBe('exit')
    expect(stageIndexAt(schedule, schedule.exit + 1)).toBe(STAGE_IDS.length)
  })

  it('steps a stage at a time and leaves the request at its ends', () => {
    expect(stepStage(schedule, arriveAt(schedule, 2), 1)).toBe(3)
    expect(stepStage(schedule, settleAt(schedule, 2), -1)).toBe(1)
    expect(stepStage(schedule, settleAt(schedule, 7), 1)).toBeNull()
    expect(stepStage(schedule, 0, -1)).toBeNull()
    // on its way into the first stage, the next is the second
    expect(stepStage(schedule, 10, 1)).toBe(1)
    expect(stepStage(schedule, schedule.duration, -1)).toBe(7)
  })

  it('shows a paused stage at the end of its dwell', () => {
    expect(stageIndexAt(schedule, settleAt(schedule, 4))).toBe(4)
    expect(phaseAt(schedule, settleAt(schedule, 4))).toMatchObject({ kind: 'dwell', at: 4 })
    expect(settleAt(schedule, 4)).toBe(schedule.steps[4].end - 1)
  })
})
