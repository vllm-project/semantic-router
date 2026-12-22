import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'

import { TooltipProvider } from '../ui'
import RoutingMemoryAnatomy from './RoutingMemoryAnatomy'
import { shortRecordId, turnReadings, unscoredReason } from './routingMemoryScoring'
import {
  agentSession,
  agentSessionWithReasons,
  apiClientSession,
} from './routingMemoryTurnFixtures'
import type { SessionView } from './routingMemoryTypes'

function detail(view: SessionView, turn: number) {
  const index = turn - 1
  return renderToStaticMarkup(
    <MemoryRouter>
      <TooltipProvider>
        <RoutingMemoryAnatomy
          turn={view.turns[index]}
          next={view.turns[index + 1]}
          scope={view.summary.session_ref}
          harness={view.summary.harness}
          recordedTurns={view.summary.recorded_turns}
        />
      </TooltipProvider>
    </MemoryRouter>,
  )
}

const notes = (out: string) => out.match(/role="note"/g)?.length ?? 0

describe('why the session policy left a turn unscored', () => {
  it('reads the reason from the turn the Router built', () => {
    const view = agentSession()
    const code = (turn: number, recordedTurns = view.summary.recorded_turns) =>
      unscoredReason(view.turns[turn - 1], { recordedTurns })?.code ?? null
    // A trace with no step held yet; a scored keep; two turns led by requests
    // with no trace; a trace with no actions later on.
    expect([1, 2, 3, 4, 5, 6, 7, 8].map((turn) => code(turn))).toEqual([
      'first_turn',
      null,
      'unrecorded',
      'unrecorded',
      null,
      null,
      'no_actions',
      null,
    ])
    expect(unscoredReason(view.turns[2], { recordedTurns: 6 })?.detail).toBe(
      "This turn's first request carries no session-policy trace.",
    )
    const client = apiClientSession()
    expect(
      unscoredReason(client.turns[0], { recordedTurns: client.summary.recorded_turns })?.detail,
    ).toBe("None of this session's turns carries a session-policy trace.")
  })

  it('takes the reason a Router names, and shows one it does not know as its code', () => {
    const view = agentSessionWithReasons()
    expect(view.turns.map((turn) => unscoredReason(turn)?.label ?? null)).toEqual([
      'First instruction',
      null,
      'Side request',
      'Held tool turn',
      null,
      null,
      'No models to score',
      null,
    ])
    // The codes the routing-memory API names a turn's reason with (#8912).
    for (const code of [
      'first_instruction',
      'no_held_step',
      'no_decision',
      'tool_turn',
      'subagent',
      'side_request',
      'policy_off',
    ]) {
      const reason = unscoredReason({ ...view.turns[0], unscored_reason: code })
      expect(reason?.code).toBe(code)
      expect(reason?.label).not.toBe(code.replace(/_/g, ' '))
    }
    const unknown = unscoredReason({ ...view.turns[3], unscored_reason: 'store_lagging' })
    expect(unknown).toMatchObject({ code: 'store_lagging', label: 'store lagging' })
    // A scored turn has no reason, whatever the field says.
    expect(unscoredReason({ ...view.turns[1], unscored_reason: 'tool_turn' })).toBeNull()
  })

  it("knows a turn's tool results only from a next turn with a trace, and its cache only when scored", () => {
    const view = agentSession()
    const readings = (index: number) => turnReadings(view.turns[index], view.turns[index + 1])
    // An unscored trace reads its cache against no held step.
    expect(readings(0)).toEqual({ trace: true, cache: false, tools: true })
    expect(readings(1)).toEqual({ trace: true, cache: true, tools: false })
    expect(readings(3)).toEqual({ trace: false, cache: false, tools: true })
    expect(readings(6)).toEqual({ trace: true, cache: false, tools: true })
    expect(readings(7)).toEqual({ trace: true, cache: true, tools: false })
  })

  it('shortens a record id to its ends', () => {
    expect(shortRecordId('a323cd582543275492371dd3085960bf')).toBe('a323cd58…60bf')
    expect(shortRecordId('rr_0101')).toBe('rr_0101')
  })
})

describe('the turn detail', () => {
  it('draws an unrecorded API-client turn as one note, two columns and N records', () => {
    const out = detail(apiClientSession(), 1)
    expect(notes(out)).toBe(1)
    expect(out).toContain('aria-label="Not scored: No policy trace"')
    expect(out).toContain('>unrecorded<')
    expect(out).toContain('None of this session&#x27;s turns carries a session-policy trace.')
    expect(out).not.toContain('Not recorded:')
    expect(out).not.toContain('Decision anatomy')
    expect(out).toContain('@[40rem]:grid-cols-2')
    // No trace: no source, answers or cache reading; no turn after it, so no tool results.
    for (const absent of [
      'Decision model',
      'Continuity',
      'Complexity',
      'Cache prefix',
      'Warm at turn',
      'Tool results',
      'Idle before',
      'Margin over keep',
    ])
      expect(out).not.toContain(absent)
    expect(out).toContain('>Type<')
    expect(out).toContain('>implement<')
    expect(out.match(/Same step and cost as actual/g)).toHaveLength(2)
    expect(out).toContain('3,993 records')
    expect(out).toContain('first 20 listed')
    // The ids stay folded until the expander opens.
    expect(out).toContain('aria-expanded="false"')
    expect(out).not.toContain(apiClientSession().turns[0].replay_ids[0])
    expect(out).toContain('session ended')
  })

  it("draws the session's first turn without claiming a fallback or an idle gap", () => {
    const out = detail(agentSession(), 1)
    expect(out).toContain('>first_turn<')
    expect(out).toContain('Decision model')
    expect(out).toContain('No continuity or feedback answer was recorded.')
    expect(out).not.toContain('deterministic fallback')
    expect(out).not.toContain('Idle before')
    expect(out).not.toContain('Cache prefix')
    expect(out).not.toContain('Warm at turn')
    expect(out).toContain('>Complexity<')
    expect(out).toContain('>medium<')
    // The next turn's trace read its loop.
    expect(out).toContain('5 (1)')
    expect(out).not.toContain('Decision anatomy')
  })

  it("draws a scored turn's anatomy, and leaves out tool results no trace read", () => {
    const out = detail(agentSession(), 2)
    expect(notes(out)).toBe(0)
    expect(out).toContain('Decision anatomy')
    expect(out).toContain('@[88rem]:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)_minmax(0,1fr)]')
    expect(out).toContain('rule: margin')
    expect(out).toContain('Margin over keep')
    expect(out).toContain('Cache prefix')
    expect(out).not.toContain('Tool results')
    // It runs on the session's first step, and always best is the turn's own step.
    expect(out.match(/Same step and cost as actual/g)).toHaveLength(2)
  })

  it('prices an escalation against the step it left', () => {
    const out = detail(agentSession(), 5)
    expect(out).toContain('Switch up')
    expect(out).toContain('+0.1569')
    expect(out.match(/Same step and cost as actual/g)).toHaveLength(1)
    expect(out).toMatch(/Always keep<\/th><td[^>]*><span[^>]*><span[^>]*title="Claude · Anthropic"/)
  })

  it('names a held tool turn and a decision without models when the Router does', () => {
    const view = agentSessionWithReasons()
    const tool = detail(view, 4)
    expect(tool).toContain('aria-label="Not scored: Held tool turn"')
    expect(tool).toContain('>tool_turn<')
    expect(tool).toContain('9 (2)')
    const models = detail(view, 7)
    expect(models).toContain('>no_decision<')
    expect(models).toContain('No decision matched, or the matched decision lists no models.')
    expect(models).toContain('Idle before')
    expect(models).not.toContain('Cache prefix')
  })

  it('draws a turn whose decision call failed as scored, saying once why it has no answers', () => {
    const view = agentSession()
    // A margin that rounds to zero carries no sign.
    view.turns[5] = { ...view.turns[5], margin: -0.000004 }
    const out = detail(view, 6)
    expect(out).toContain('>0.0000<')
    expect(out).not.toContain('−0.0000')
    expect(out).toContain('Fallback · call failed')
    expect(out).toContain(
      'No continuity or feedback answer. The decision call failed, so the deterministic fallback decided.',
    )
    expect(out).toContain('Decision anatomy')
    expect(notes(out)).toBe(0)
  })

  it('ends the last turn without inventing its tool results', () => {
    const out = detail(agentSession(), 8)
    expect(out).not.toContain('Tool results')
    expect(out).not.toContain('Retry')
    expect(out).toContain('session ended')
    expect(out).toContain('7 records')
    expect(out).not.toContain('listed')
  })

  it('never prints NaN or Infinity in any state', () => {
    for (const view of [agentSession(), agentSessionWithReasons(), apiClientSession()]) {
      view.turns.forEach((turn) => {
        const out = detail(view, turn.turn)
        expect(out).not.toContain('NaN')
        expect(out).not.toContain('Infinity')
      })
    }
  })
})
