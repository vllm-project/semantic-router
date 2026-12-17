import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

import { actionIcon, ruleInfo, sourceInfo, warmth } from './routingMemoryIcons'

describe('routing-memory icon vocabulary', () => {
  it("knows every rule the session policy reports, from the Router's own source", () => {
    const policy = readFileSync(
      new URL('../../../../src/semantic-router/pkg/sessionpolicy/policy.go', import.meta.url),
      'utf8',
    )
    const rules = new Set([
      ...[...policy.matchAll(/firstRule\([^,]+,\s*"([a-z_]+)"\)/g)].map((match) => match[1]),
      ...[...policy.matchAll(/explicit = "([a-z_]+)"/g)].map((match) => match[1]),
      ...[...policy.matchAll(/best, rule = ActionKeep, "([a-z_]+)"/g)].map((match) => match[1]),
    ])
    expect(rules.size).toBeGreaterThanOrEqual(8)
    for (const rule of rules) {
      expect(ruleInfo(rule).detail, rule).not.toMatch(/^The policy's rule/)
    }
    expect(ruleInfo('min_dwell').kind).toBe('hold')
    expect(ruleInfo('max_switches').kind).toBe('hold')
    expect(ruleInfo('margin').kind).toBe('hold')
    expect(ruleInfo('explicit_deeper').kind).toBe('ask')
    expect(ruleInfo('down_needs_a_reason').kind).toBe('guard')
    expect(ruleInfo('a_new_rule').label).toBe('a new rule')
  })

  it('tells who answered a turn, and why a fallback fell back', () => {
    expect(sourceInfo({ source: 'system_one' }).tone).toBe('model')
    expect(sourceInfo({ source: 'fallback', fallback_cause: 'unavailable' }).label).toBe(
      'Fallback · call failed',
    )
    expect(sourceInfo({ source: 'fallback', fallback_cause: 'unanswered' }).label).toBe(
      'Fallback · unanswered',
    )
    expect(sourceInfo({ source: 'fallback', fallback_cause: 'cue' }).label).toBe('Fallback · cue')
    expect(sourceInfo({ source: 'fallback' }).label).toBe('Fallback')
    expect(sourceInfo({ source: 'unrecorded' }).tone).toBe('none')
  })

  it('bands P(warm) and gives every action an icon', () => {
    expect(warmth(0.85).label).toBe('Warm')
    expect(warmth(0.5).label).toBe('Cooling')
    expect(warmth(0).label).toBe('Cold')
    const icons = ['keep', 'effort_up', 'model_up', 'next_model', 'down', 'fresh', 'return'].map(
      actionIcon,
    )
    expect(new Set(icons).size).toBe(7)
    expect(actionIcon('something_else')).toBeTruthy()
  })
})
