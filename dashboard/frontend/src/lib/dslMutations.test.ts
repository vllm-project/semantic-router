import { describe, expect, it } from 'vitest'

import type { BoolExprNode } from '@/types/dsl'

import {
  deleteRoute,
  deleteSignal,
  serializeBoolExpr,
  serializeFields,
  updateModel,
  updatePlugin,
  updateRoute,
  updateSignal,
} from './dslMutations'

describe('DSL string literals written by Builder mutations', () => {
  it('escapes quotes, backslashes, and newlines in field values', () => {
    expect(
      serializeFields({
        description: 'Prompts with numbered list items such as "1. ..."',
        pattern: String.raw`(?m)^\s*\d+\.\s+\bstep\b`,
        note: 'first line\nsecond line',
      }),
    ).toBe(
      [
        String.raw`  description: "Prompts with numbered list items such as \"1. ...\""`,
        String.raw`  pattern: "(?m)^\\s*\\d+\\.\\s+\\bstep\\b"`,
        String.raw`  note: "first line\nsecond line"`,
      ].join('\n'),
    )
  })

  it('keeps an unchanged signal save parseable', () => {
    const source = [
      'SIGNAL keyword numbered_steps {',
      String.raw`  description: "Prompts with numbered list items such as \"1. ...\""`,
      '}',
      '',
    ].join('\n')

    expect(
      updateSignal(source, 'keyword', 'numbered_steps', {
        description: 'Prompts with numbered list items such as "1. ..."',
      }),
    ).toBe(source)
  })

  it('escapes route descriptions and model references', () => {
    const updated = updateRoute('ROUTE support {\n  PRIORITY 1\n}\n', 'support', {
      description: 'Answers "how do I" questions',
      priority: 5,
      models: [{ model: 'model "a"', effort: 'high' }],
      plugins: [],
    })

    expect(updated).toContain(
      String.raw`ROUTE support (description = "Answers \"how do I\" questions") {`,
    )
    expect(updated).toContain(String.raw`MODEL "model \"a\"" (effort = "high")`)
  })
})

describe('DSL numbers written by Builder mutations', () => {
  it('writes field and nested numbers without scientific notation', () => {
    expect(
      serializeFields({
        threshold: 1e-7,
        negative: -1e-8,
        large: 1e21,
        nested: {
          weight: 1.25e-9,
          values: [2e-7, -3e-8],
        },
      }),
    ).toBe(
      [
        '  threshold: 0.0000001',
        '  negative: -0.00000001',
        '  large: 1000000000000000000000.0',
        '  nested: {',
        '    weight: 0.00000000125',
        '    values: [0.0000002, -0.00000003]',
        '  }',
      ].join('\n'),
    )
  })

  it('writes route model weights without scientific notation', () => {
    const updated = updateRoute('ROUTE support {\n  PRIORITY 1\n}\n', 'support', {
      priority: 1,
      models: [
        { model: 'small', weight: 1e-7 },
        { model: 'smaller', weight: 2e-8 },
      ],
      plugins: [],
    })

    expect(updated).toContain(
      ['  MODEL "small" (weight = 0.0000001),', '        "smaller" (weight = 0.00000002)'].join(
        '\n',
      ),
    )
    expect(updated).not.toContain('e-')
  })

  it('rejects non-finite field numbers', () => {
    expect(() => serializeFields({ threshold: Infinity })).toThrow(
      'Cannot serialize a non-finite DSL number: Infinity',
    )
    expect(() => serializeFields({ threshold: Number.NaN })).toThrow(
      'Cannot serialize a non-finite DSL number: NaN',
    )
  })
})

describe('Builder mutations of blocks whose headers contain DSL strings', () => {
  it('updates and deletes a signal whose name needs quotes', () => {
    const source =
      'SIGNAL domain "computer science" {\n  description: "Computer science prompts."\n}\n'

    expect(
      updateSignal(source, 'domain', 'computer science', { description: 'Programming prompts.' }),
    ).toBe('SIGNAL domain "computer science" {\n  description: "Programming prompts."\n}\n')
    expect(deleteSignal(source, 'domain', 'computer science')).toBe('')
  })

  it('updates and deletes a route whose description contains parentheses or braces', () => {
    const description = 'Answer coding questions (debugging and {reviews}).'
    const source = `ROUTE coding_help (description = "${description}") {\n  PRIORITY 100\n}\n`
    const updated = updateRoute(source, 'coding_help', {
      description,
      priority: 150,
      models: [],
      plugins: [],
    })

    expect(updated).toContain(
      `ROUTE coding_help (description = "${description}") {\n  PRIORITY 150`,
    )
    expect(updated).not.toContain('PRIORITY 100')
    expect(deleteRoute(source, 'coding_help')).toBe('')
  })

  it('updates a route and a plugin whose names need quotes', () => {
    expect(
      updateRoute('ROUTE "coding help" {\n  PRIORITY 1\n}\n', 'coding help', {
        priority: 2,
        models: [],
        plugins: [],
      }),
    ).toContain('ROUTE "coding help" {\n  PRIORITY 2')
    expect(
      updatePlugin('PLUGIN "team cache" response_cache {\n}\n', 'team cache', 'response_cache', {
        enabled: true,
      }),
    ).toBe('PLUGIN "team cache" response_cache {\n  enabled: true\n}\n')
  })

  it('quotes route plugin references whose names need quotes', () => {
    const updated = updateRoute('ROUTE support {\n  PRIORITY 1\n}\n', 'support', {
      priority: 1,
      models: [],
      plugins: [
        { name: 'team cache' },
        { name: 'team guard', fields: { enabled: true } },
        { name: 'response_cache' },
      ],
    })

    expect(updated).toContain('  PLUGIN "team cache"\n')
    expect(updated).toContain('  PLUGIN "team guard" {\n    enabled: true\n  }\n')
    expect(updated).toContain('  PLUGIN response_cache\n')
  })

  it('writes names that are DSL identifiers without quotes', () => {
    expect(
      updateSignal('SIGNAL keyword urgent-requests {\n}\n', 'keyword', 'urgent-requests', {
        keywords: ['urgent'],
      }),
    ).toBe('SIGNAL keyword urgent-requests {\n  keywords: ["urgent"]\n}\n')
    expect(updateModel('MODEL qwen3-8b {\n}\n', 'qwen3-8b', { param_size: '8B' })).toBe(
      'MODEL qwen3-8b {\n  param_size: "8B"\n}\n',
    )
  })
})

describe('route conditions written by the Builder route form', () => {
  const pos = { Line: 1, Column: 1 }
  const keyword = (signalName: string): BoolExprNode => ({
    type: 'signal_ref',
    signalType: 'keyword',
    signalName,
    pos,
  })
  const and = (left: BoolExprNode, right: BoolExprNode): BoolExprNode => ({
    type: 'and',
    left,
    right,
    pos,
  })
  const or = (left: BoolExprNode, right: BoolExprNode): BoolExprNode => ({
    type: 'or',
    left,
    right,
    pos,
  })
  const not = (expr: BoolExprNode): BoolExprNode => ({ type: 'not', expr, pos })

  it('keeps the AND group a NOT applies to', () => {
    expect(
      serializeBoolExpr(
        and(
          keyword('legal_terms'),
          not(and(keyword('opinion_request'), not(keyword('risk_markers')))),
        ),
      ),
    ).toBe(
      'keyword("legal_terms") AND NOT (keyword("opinion_request") AND NOT keyword("risk_markers"))',
    )
  })

  it('writes other NOT operands as before', () => {
    expect(serializeBoolExpr(not(keyword('a')))).toBe('NOT keyword("a")')
    expect(serializeBoolExpr(not(or(keyword('a'), keyword('b'))))).toBe(
      'NOT (keyword("a") OR keyword("b"))',
    )
    expect(serializeBoolExpr(not(not(keyword('a'))))).toBe('NOT NOT keyword("a")')
  })
})
