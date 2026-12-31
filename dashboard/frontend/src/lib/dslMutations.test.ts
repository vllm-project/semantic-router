import { describe, expect, it } from 'vitest'

import type { BoolExprNode } from '@/types/dsl'

import {
  addModel,
  addPlugin,
  addProjection,
  addProjectionPartition,
  addRoute,
  addSignal,
  deleteModel,
  deletePlugin,
  deleteProjection,
  deleteProjectionPartition,
  deleteRoute,
  deleteSignal,
  findBlock,
  renameSignal,
  serializeBoolExpr,
  serializeFields,
  updateModel,
  updatePlugin,
  updateProjection,
  updateProjectionPartition,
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

  it('serializes per-model request_params inline in MODEL options', () => {
    const updated = updateRoute('ROUTE support {\n  PRIORITY 1\n}\n', 'support', {
      priority: 1,
      models: [
        {
          model: 'gemma4',
          reasoning: true,
          requestParams: {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
            blocked_params: ['min_p'],
          },
        },
      ],
      plugins: [],
    })

    expect(updated).toContain(
      'MODEL "gemma4" (reasoning = true, request_params = {temperature: 1, top_p: 0.95, top_k: 64, blocked_params: ["min_p"]})',
    )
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

describe('DSL map keys written by Builder mutations', () => {
  it('keeps the quotes of candidate names when a route is saved', () => {
    const route = (priority: number) =>
      [
        'ROUTE pick_local {',
        `  PRIORITY ${priority}`,
        '',
        '  MODEL "llama-8b",',
        '        "qwen3:32b"',
        '',
        '  ALGORITHM systemone {',
        '    systemone: {',
        '      candidates: { llama-8b: "fast", "qwen3:32b": "deep" }',
        '      instructions: "Which model should answer?"',
        '    }',
        '  }',
        '',
        '}',
        '',
      ].join('\n')

    expect(
      updateRoute(route(1), 'pick_local', {
        priority: 2,
        models: [{ model: 'llama-8b' }, { model: 'qwen3:32b' }],
        algorithm: {
          algoType: 'systemone',
          fields: {
            systemone: {
              candidates: { 'llama-8b': 'fast', 'qwen3:32b': 'deep' },
              instructions: 'Which model should answer?',
            },
          },
        },
        plugins: [],
      }),
    ).toBe(route(2))
  })

  it('quotes only the keys that are not identifiers, on one line and on several', () => {
    expect(
      serializeFields({
        short: { 'org/model-v1.5': 1, 'employee id': 2, 'a"b': 3 },
        long: { _a: 1, 'qwen3:latest': 2, '7b': 3, 模型: 4, '': 5, 'a\\b': { 'c:d': ['e'] } },
        list: [{ 'qwen3:32b': true }],
      }),
    ).toBe(
      [
        String.raw`  short: { org/model-v1.5: 1, "employee id": 2, "a\"b": 3 }`,
        '  long: {',
        '    _a: 1',
        '    "qwen3:latest": 2',
        '    "7b": 3',
        '    "模型": 4',
        '    "": 5',
        String.raw`    "a\\b": {`,
        '      "c:d": ["e"]',
        '    }',
        '  }',
        '  list: [',
        '    { "qwen3:32b": true }',
        '  ]',
      ].join('\n'),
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

// As in the DSL lexer (pkg/dsl/parser.go), braces in strings and # comments are not structural.
describe('Builder mutations of blocks whose strings or comments contain braces', () => {
  const ROUTE_AFTER = 'ROUTE other {\n  PRIORITY 2\n}\n'
  const MODEL_AFTER = 'MODEL other {\n  param_size: "8B"\n}\n'
  const signal = (line: string) => `SIGNAL keyword k {\n  ${line}\n}\n`

  // One line of a block body, as DSL source.
  const lines: Array<[string, string]> = [
    ['an unmatched closing brace in a string', 'description: "close } here"'],
    ['an unmatched opening brace in a string', 'description: "open { here"'],
    ['a closing brace before an opening brace in a string', 'description: "first } then {"'],
    ['balanced braces in a string', 'description: "balanced {x}"'],
    ['a closing brace between escaped quotes', String.raw`description: "say \"}\" now"`],
    ['a closing brace after an escaped backslash', String.raw`description: "path\\}"`],
    ['a string that ends in an escaped backslash', String.raw`keywords: ["dir\\", "}"]`],
    ['a closing brace in a string that spans lines', 'description: "first line\n} second"'],
    ['a # in a string in a nested block', 'labels: { tag: "#1" }'],
    ['a closing brace in a string in a nested block', 'nested: {\n    inner: "close } here"\n  }'],
    ['an unmatched closing brace in a comment', '# close } here'],
    ['an unmatched opening brace in a comment', '# open { here'],
    ['a closing brace in a comment after a field', 'operator: "OR" # close } here'],
    ['a quote in a comment', '# say "hi'],
  ]

  it.each(lines)('findBlock ends a block with %s at its own closing brace', (_, line) => {
    expect(findBlock(signal(line) + ROUTE_AFTER, 'SIGNAL', 'keyword', 'k')?.body).toBe(signal(line))
  })

  it.each(lines)('addSignal inserts after a last signal with %s', (_, line) => {
    expect(addSignal(signal(line) + ROUTE_AFTER, 'keyword', 'added', { operator: 'OR' })).toBe(
      `${signal(line)}\nSIGNAL keyword added {\n  operator: "OR"\n}\n${ROUTE_AFTER}`,
    )
  })

  it('saves a route whose plugin system_prompt holds an unmatched closing brace', () => {
    const source =
      'ROUTE r {\n  PRIORITY 1\n  PLUGIN system_prompt {\n    system_prompt: "close } here"\n  }\n}\n\n' +
      ROUTE_AFTER
    const plugins = [{ name: 'system_prompt', fields: { system_prompt: 'close } here' } }]

    expect(updateRoute(source, 'r', { priority: 5, models: [], plugins })).toBe(
      'ROUTE r {\n  PRIORITY 5\n\n  PLUGIN system_prompt {\n    system_prompt: "close } here"\n  }\n}\n' +
        ROUTE_AFTER,
    )
  })

  it('saves a keyword signal whose keyword holds an unmatched opening brace', () => {
    const source = `${signal('operator: "OR"\n  keywords: ["{"]')}${ROUTE_AFTER}`

    expect(updateSignal(source, 'keyword', 'k', { operator: 'AND', keywords: ['{'] })).toBe(
      `${signal('operator: "AND"\n  keywords: ["{"]')}${ROUTE_AFTER}`,
    )
  })

  // Each Builder mutation finds its block with findBlock or, to insert after it, findBlockFromIndex.
  type Operation = [string, string, (source: string) => string, (block: string) => string]
  const fields = { description: 'saved' }
  const saved = (header: string) => `${header} {\n  description: "saved"\n}\n`
  const blockOperations: Operation[] = [
    ['updateModel', 'MODEL m', (s) => updateModel(s, 'm', fields), () => saved('MODEL m')],
    ['deleteModel', 'MODEL m', (s) => deleteModel(s, 'm'), () => ''],
    ['addModel', 'MODEL m', (s) => addModel(s, 'n', fields), (b) => `${b}\n${saved('MODEL n')}`],
    [
      'updateSignal',
      'SIGNAL keyword k',
      (s) => updateSignal(s, 'keyword', 'k', fields),
      () => saved('SIGNAL keyword k'),
    ],
    ['deleteSignal', 'SIGNAL keyword k', (s) => deleteSignal(s, 'keyword', 'k'), () => ''],
    [
      'addSignal',
      'SIGNAL keyword k',
      (s) => addSignal(s, 'keyword', 'n', fields),
      (b) => `${b}\n${saved('SIGNAL keyword n')}`,
    ],
    [
      'renameSignal',
      'SIGNAL keyword k',
      (s) => renameSignal(s, 'keyword', 'k', 'n'),
      (b) => b.replace('SIGNAL keyword k', 'SIGNAL keyword n'),
    ],
    ...(['partition', 'score', 'mapping'] as const).flatMap((kind): Operation[] => [
      [
        `updateProjection (${kind})`,
        `PROJECTION ${kind} p`,
        (s) => updateProjection(s, kind, 'p', fields),
        () => saved(`PROJECTION ${kind} p`),
      ],
      [
        `deleteProjection (${kind})`,
        `PROJECTION ${kind} p`,
        (s) => deleteProjection(s, kind, 'p'),
        () => '',
      ],
      [
        `addProjection (${kind})`,
        `PROJECTION ${kind} p`,
        (s) => addProjection(s, kind, 'n', fields),
        (b) => `${b}\n${saved(`PROJECTION ${kind} n`)}`,
      ],
    ]),
    [
      'updateProjectionPartition',
      'PROJECTION partition p',
      (s) => updateProjectionPartition(s, 'p', fields),
      () => saved('PROJECTION partition p'),
    ],
    [
      'deleteProjectionPartition',
      'PROJECTION partition p',
      (s) => deleteProjectionPartition(s, 'p'),
      () => '',
    ],
    [
      'addProjectionPartition',
      'PROJECTION partition p',
      (s) => addProjectionPartition(s, 'n', fields),
      (b) => `${b}\n${saved('PROJECTION partition n')}`,
    ],
    [
      'updatePlugin',
      'PLUGIN p system_prompt',
      (s) => updatePlugin(s, 'p', 'system_prompt', fields),
      () => saved('PLUGIN p system_prompt'),
    ],
    [
      'deletePlugin',
      'PLUGIN p system_prompt',
      (s) => deletePlugin(s, 'p', 'system_prompt'),
      () => '',
    ],
    [
      'addPlugin',
      'PLUGIN p system_prompt',
      (s) => addPlugin(s, 'n', 'system_prompt', fields),
      (b) => `${b}\n${saved('PLUGIN n system_prompt')}`,
    ],
  ]
  const routeInput = { priority: 5, models: [], plugins: [] }
  const savedRoute = (name: string) => `ROUTE ${name} {\n  PRIORITY 5\n\n}\n`
  const routeOperations: Operation[] = [
    ['updateRoute', 'ROUTE r', (s) => updateRoute(s, 'r', routeInput), () => savedRoute('r')],
    ['deleteRoute', 'ROUTE r', (s) => deleteRoute(s, 'r'), () => ''],
    ['addRoute', 'ROUTE r', (s) => addRoute(s, 'n', routeInput), (b) => `${b}\n${savedRoute('n')}`],
  ]

  describe.each([
    [
      'an unmatched closing brace in a string',
      'description: "close } here"',
      'PLUGIN system_prompt {\n    system_prompt: "close } here"\n  }',
    ],
    ['an unmatched opening brace in a comment', '# open { here', '# open { here'],
  ])('a block with %s', (_, line, routeLine) => {
    it.each(blockOperations)('%s', (_, header, mutate, expected) => {
      const block = `${header} {\n  ${line}\n}\n`
      expect(mutate(block + ROUTE_AFTER)).toBe(expected(block) + ROUTE_AFTER)
    })

    it.each(routeOperations)('%s', (_, header, mutate, expected) => {
      const block = `${header} {\n  PRIORITY 1\n  ${routeLine}\n}\n`
      expect(mutate(block + MODEL_AFTER)).toBe(expected(block) + MODEL_AFTER)
    })
  })

  // findBlockFromIndex scans from the start of the header, not from its opening brace.
  it.each(['close } here', 'open { here'])(
    'inserts a route after a last route whose description is "%s"',
    (description) => {
      const route = `ROUTE r (description = "${description}") {\n  PRIORITY 1\n}\n`

      expect(addRoute(route + MODEL_AFTER, 'n', routeInput)).toBe(
        `${route}\n${savedRoute('n')}${MODEL_AFTER}`,
      )
    },
  )

  it('leaves a block that does not close as written', () => {
    const source = 'SIGNAL keyword k {\n  operator: "OR"\n'

    expect(findBlock(source, 'SIGNAL', 'keyword', 'k')).toBeNull()
    expect(updateSignal(source, 'keyword', 'k', fields)).toBe(source)
    expect(addSignal(source, 'keyword', 'n', fields)).toBe(
      `${saved('SIGNAL keyword n')}\n${source}`,
    )
  })

  // The lexer rejects an unterminated string; like pkg/dsl's block splitter, the scan takes it
  // to run to the end of the source, so the block it is in does not close.
  it('leaves a block with an unterminated string as written', () => {
    const source = signal('description: "unterminated }') + ROUTE_AFTER

    expect(findBlock(source, 'SIGNAL', 'keyword', 'k')).toBeNull()
    expect(updateSignal(source, 'keyword', 'k', fields)).toBe(source)
  })

  it('edits a block that comes before a malformed one', () => {
    const malformed = 'SIGNAL keyword broken {\n  description: "unterminated }\n}\n'

    expect(updateSignal(signal('operator: "OR"') + malformed, 'keyword', 'k', fields)).toBe(
      saved('SIGNAL keyword k') + malformed,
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
