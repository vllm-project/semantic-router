import { describe, expect, it } from 'vitest'

import { updateSignal } from '@/lib/dslMutations'
import type { ASTProgram } from '@/types/dsl'
import {
  chooseDefaultBuilderRoutingScope,
  listBuilderRoutingScopes,
  listReferenceableSignals,
  mutateBuilderRecipeSource,
  resolveBuilderRoutingScope,
  summarizeBuilderRoutingScopes,
} from './builderPageRoutingScopeSupport'

const emptyProgram = (): ASTProgram => ({
  signals: [],
  routes: [],
  plugins: [],
  models: [],
})

describe('summarizeBuilderRoutingScopes', () => {
  it('includes recipe-owned entities and scoped declarations', () => {
    const ast: ASTProgram = {
      ...emptyProgram(),
      models: [{ name: 'shared-model', fields: {}, pos: { Line: 1, Column: 1 } }],
      entrypoints: [
        {
          modelNames: ['vllm-sr/balanced'],
          recipe: 'balanced',
          pos: { Line: 2, Column: 1 },
        },
      ],
      recipes: [
        {
          name: 'balanced',
          pos: { Line: 3, Column: 1 },
          program: {
            ...emptyProgram(),
            signals: [
              {
                signalType: 'keyword',
                name: 'balanced-keyword',
                fields: {},
                pos: { Line: 4, Column: 1 },
              },
            ],
            routes: [
              {
                name: 'balanced-route',
                priority: 100,
                when: null,
                models: [],
                plugins: [],
                pos: { Line: 5, Column: 1 },
              },
            ],
          },
        },
      ],
    }

    expect(summarizeBuilderRoutingScopes(ast, null)).toMatchObject({
      signalCount: 1,
      routeCount: 1,
      recipeCount: 1,
      entrypointCount: 1,
    })
  })

  it('treats WASM null collections as empty arrays', () => {
    const ast = {
      signals: null,
      routes: null,
      plugins: null,
      models: [],
      entrypoints: null,
      recipes: [
        {
          name: 'balanced',
          program: {
            signals: null,
            routes: null,
            plugins: null,
          },
        },
      ],
    } as unknown as ASTProgram

    const source = `
ENTRYPOINT { model_names: ["vllm-sr/balanced"] recipe: "balanced" }
RECIPE balanced {
  SIGNAL keyword intent { keywords: ["hello"] }
  PROJECTION score effort { method: "weighted_sum" }
  ROUTE balanced_route { MODEL shared }
}`
    expect(() => summarizeBuilderRoutingScopes(ast, null, source)).not.toThrow()
    expect(summarizeBuilderRoutingScopes(ast, null, source)).toMatchObject({
      signalCount: 1,
      routeCount: 1,
      pluginCount: 0,
      recipeCount: 1,
      entrypointCount: 1,
      projectionScoreCount: 1,
    })
  })
})

describe('Builder routing scope navigation', () => {
  const scopedAst: ASTProgram = {
    ...emptyProgram(),
    models: [{ name: 'shared-model', fields: {}, pos: { Line: 1, Column: 1 } }],
    entrypoints: [
      {
        modelNames: ['vllm-sr/mom-v1-blend'],
        recipe: 'balanced',
        pos: { Line: 2, Column: 1 },
      },
    ],
    recipes: [
      {
        name: 'balanced',
        pos: { Line: 3, Column: 1 },
        program: {
          ...emptyProgram(),
          signals: [
            {
              signalType: 'keyword',
              name: 'balanced-keyword',
              fields: {},
              pos: { Line: 4, Column: 1 },
            },
          ],
        },
      },
    ],
  }

  it('maps recipe scopes to entrypoint model names and shared models', () => {
    expect(listBuilderRoutingScopes(scopedAst)).toEqual([
      {
        id: 'global',
        label: 'Shared model catalog',
        recipeName: null,
        modelNames: [],
      },
      {
        id: 'recipe:balanced',
        label: 'balanced',
        recipeName: 'balanced',
        modelNames: ['vllm-sr/mom-v1-blend'],
      },
    ])
    expect(resolveBuilderRoutingScope(scopedAst, 'recipe:balanced')).toMatchObject({
      models: [{ name: 'shared-model' }],
      signals: [{ name: 'balanced-keyword' }],
      recipes: [],
    })
    expect(chooseDefaultBuilderRoutingScope(scopedAst)).toBe('recipe:balanced')
  })

  it('applies mutations only inside the selected recipe', () => {
    const source = `MODEL shared {}
RECIPE balanced {
  SIGNAL keyword balanced-keyword {
    keywords: ["before"]
  }
}
RECIPE speed {
  SIGNAL keyword speed-keyword {
    keywords: ["unchanged"]
  }
}`

    const mutated = mutateBuilderRecipeSource(source, 'balanced', (program) =>
      updateSignal(program, 'keyword', 'balanced-keyword', { keywords: ['after'] }),
    )

    expect(mutated).toContain('keywords: ["after"]')
    expect(mutated).toContain('keywords: ["unchanged"]')
  })

  it('applies mutations inside a recipe whose description contains parentheses or braces', () => {
    const source = `RECIPE balanced (description = "Everyday routing (beta, {draft})") {
  SIGNAL keyword balanced-keyword {
    keywords: ["before"]
  }
}`

    const mutated = mutateBuilderRecipeSource(source, 'balanced', (program) =>
      updateSignal(program, 'keyword', 'balanced-keyword', { keywords: ['after'] }),
    )

    expect(mutated).toBe(`RECIPE balanced (description = "Everyday routing (beta, {draft})") {
  SIGNAL keyword balanced-keyword {
    keywords: ["after"]
  }
}`)
  })

  // As in the DSL lexer (pkg/dsl/parser.go), braces in strings and # comments are not structural.
  it.each([
    [
      'a string',
      `RECIPE balanced {
  SIGNAL keyword balanced-keyword {
    description: "close } here"
    keywords: ["before"]
  }
}
`,
    ],
    [
      'a comment',
      `RECIPE balanced {
  # open { here
  SIGNAL keyword balanced-keyword {
    description: "close } here"
    keywords: ["before"]
  }
}
`,
    ],
  ])('applies mutations inside a recipe with a brace in %s', (_, recipe) => {
    const speed = `RECIPE speed {
  SIGNAL keyword speed-keyword {
    keywords: ["unchanged"]
  }
}
`

    const mutated = mutateBuilderRecipeSource(recipe + speed, 'balanced', (program) =>
      updateSignal(program, 'keyword', 'balanced-keyword', {
        description: 'close } here',
        keywords: ['after'],
      }),
    )

    expect(mutated).toBe(recipe.replace('"before"', '"after"') + speed)
  })

  it('keeps bindings-only default routing visible and isolates recipe bindings', () => {
    const binding = { deployment: 'shared' }
    const ast: ASTProgram = { ...scopedAst, modelBindings: { embedding: binding } }
    expect(chooseDefaultBuilderRoutingScope(ast)).toBe('global')
    expect(resolveBuilderRoutingScope(ast, 'global')?.modelBindings).toEqual({ embedding: binding })
    expect(resolveBuilderRoutingScope(ast, 'recipe:balanced')?.modelBindings).toBeUndefined()
  })
})

describe('listReferenceableSignals', () => {
  const pos = { Line: 1, Column: 1 }

  it('offers the role an authz binding grants, not the binding name', () => {
    const available = listReferenceableSignals([
      { signalType: 'authz', name: 'admins', fields: { role: 'admin' }, pos },
      { signalType: 'authz', name: 'admin-tokens', fields: { role: 'admin' }, pos },
    ])

    expect(available).toEqual([{ signalType: 'authz', name: 'admin' }])
    expect(available.some((signal) => signal.name === 'admins')).toBe(false)
  })

  it('expands complexity levels and projection outputs', () => {
    expect(
      listReferenceableSignals(
        [{ signalType: 'complexity', name: 'difficulty', fields: {}, pos }],
        [{ name: 'band', outputs: [{ name: 'band_low' }], pos }],
      ),
    ).toEqual([
      { signalType: 'complexity', name: 'difficulty:easy' },
      { signalType: 'complexity', name: 'difficulty:medium' },
      { signalType: 'complexity', name: 'difficulty:hard' },
      { signalType: 'projection', name: 'band_low' },
    ])
  })
})
