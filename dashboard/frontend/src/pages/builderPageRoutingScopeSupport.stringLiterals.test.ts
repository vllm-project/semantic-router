import { describe, expect, it } from 'vitest'

import { mutateBuilderRecipeSource } from './builderPageRoutingScopeSupport'

describe('mutateBuilderRecipeSource: multi-line strings in a recipe body', () => {
  it('preserves a multi-line string whose continuation lines sit at column 0', () => {
    // DSL String token is "(?:[^"\\]|\\.)*" (pkg/dsl/parser.go), which allows
    // raw newlines inside a string. A user can author a recipe like this.
    const source = [
      'MODEL m {}',
      'RECIPE balanced (description = "balanced") {',
      'PLUGIN semantic-cache cache_1 (description = "step one',
      'step two") {',
      '  threshold = 0.9',
      '}',
      '}',
    ].join('\n')

    const mutated = mutateBuilderRecipeSource(source, 'balanced', (program) =>
      program.replace('threshold = 0.9', 'threshold = 0.95'),
    )

    // The string content must be unchanged: "step one\nstep two".
    expect(mutated).toContain('description = "step one\nstep two") {')
    expect(mutated).toContain('threshold = 0.95')
  })

  it('preserves a multi-line string when the recipe body is flush-left', () => {
    const source = [
      'RECIPE balanced {',
      'SIGNAL keyword k1 { keywords: ["a"] }',
      'PLUGIN semantic-cache cache_1 (description = "line one',
      'line two") {',
      'threshold = 0.9',
      '}',
      '}',
    ].join('\n')

    const mutated = mutateBuilderRecipeSource(source, 'balanced', (program) =>
      program.replace('keywords: ["a"]', 'keywords: ["b"]'),
    )

    expect(mutated).toContain('description = "line one\nline two") {')
    expect(mutated).toContain('keywords: ["b"]')
  })
})

describe('mutateBuilderRecipeSource: a # comment in a recipe body', () => {
  it('does not let a quote inside a comment open a string', () => {
    const source = [
      'RECIPE balanced {',
      '# note "quoted',
      'SIGNAL keyword k1 { keywords: ["a"] }',
      '}',
    ].join('\n')

    const mutated = mutateBuilderRecipeSource(source, 'balanced', (program) =>
      program.replace('keywords: ["a"]', 'keywords: ["b"]'),
    )

    expect(mutated).toContain('# note "quoted')
    expect(mutated).toContain('\n  SIGNAL keyword k1 { keywords: ["b"] }')
  })
})

