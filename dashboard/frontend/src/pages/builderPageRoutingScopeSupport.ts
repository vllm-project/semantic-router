import { findDslBlockHeader } from '@/lib/dslHeaders'
import { findBlockClose } from '@/lib/dslMutations'
import type { ASTProgram, ASTProjectionMappingDecl, ASTSignalDecl, SymbolTable } from '@/types/dsl'
import type { AvailableSignal } from './builderPageTypes'

export interface BuilderRoutingScope {
  id: string
  label: string
  recipeName: string | null
  modelNames: string[]
}

export function listBuilderRoutingScopes(ast: ASTProgram | null): BuilderRoutingScope[] {
  if (!ast) return []

  const entrypointsByRecipe = new Map<string, string[]>()
  for (const entrypoint of ast.entrypoints ?? []) {
    const current = entrypointsByRecipe.get(entrypoint.recipe) ?? []
    entrypointsByRecipe.set(entrypoint.recipe, [...current, ...entrypoint.modelNames])
  }

  return [
    {
      id: 'global',
      label: hasDefaultRouting(ast) ? 'Default routing' : 'Shared model catalog',
      recipeName: null,
      modelNames: [],
    },
    ...(ast.recipes ?? []).map((recipe) => ({
      id: `recipe:${recipe.name}`,
      label: recipe.name,
      recipeName: recipe.name,
      modelNames: Array.from(new Set(entrypointsByRecipe.get(recipe.name) ?? [])),
    })),
  ]
}

export function resolveBuilderRoutingScope(
  ast: ASTProgram | null,
  scopeId: string,
): ASTProgram | null {
  if (!ast) return null
  if (scopeId === 'global') {
    return {
      ...ast,
      entrypoints: [],
      recipes: [],
    }
  }

  const recipeName = scopeId.startsWith('recipe:') ? scopeId.slice('recipe:'.length) : ''
  const recipe = ast.recipes?.find((candidate) => candidate.name === recipeName)
  if (!recipe) return null

  return {
    ...recipe.program,
    models: ast.models ?? [],
    entrypoints: [],
    recipes: [],
  }
}

// Route conditions reference complexity signals by level and authz bindings by
// the role they grant, which is what the Router's authz signal emits.
export function listReferenceableSignals(
  signals: ASTSignalDecl[] = [],
  projectionMappings: ASTProjectionMappingDecl[] = [],
): AvailableSignal[] {
  const result: AvailableSignal[] = []
  for (const s of signals) {
    if (s.signalType === 'complexity') {
      result.push({ signalType: s.signalType, name: `${s.name}:easy` })
      result.push({ signalType: s.signalType, name: `${s.name}:medium` })
      result.push({ signalType: s.signalType, name: `${s.name}:hard` })
    } else if (s.signalType === 'authz') {
      const role = s.fields.role
      if (
        typeof role === 'string' &&
        role &&
        !result.some((signal) => signal.signalType === 'authz' && signal.name === role)
      ) {
        result.push({ signalType: 'authz', name: role })
      }
    } else {
      result.push({ signalType: s.signalType, name: s.name })
    }
  }
  for (const mapping of projectionMappings) {
    for (const output of mapping.outputs ?? []) {
      result.push({ signalType: 'projection', name: output.name })
    }
  }
  return result
}

export function chooseDefaultBuilderRoutingScope(ast: ASTProgram | null): string {
  if (!ast?.recipes?.length) return 'global'

  return hasDefaultRouting(ast) ? 'global' : `recipe:${ast.recipes[0].name}`
}

function hasDefaultRouting(ast: ASTProgram): boolean {
  return (
    Boolean(ast.strategy) ||
    Boolean(ast.sessionNamespace) ||
    ast.candidateRequirements != null ||
    Object.keys(ast.modelBindings ?? {}).length > 0 ||
    (ast.signals?.length ?? 0) > 0 ||
    (ast.routes?.length ?? 0) > 0 ||
    (ast.plugins?.length ?? 0) > 0 ||
    (ast.projectionPartitions?.length ?? 0) > 0 ||
    (ast.projectionScores?.length ?? 0) > 0 ||
    (ast.projectionMappings?.length ?? 0) > 0
  )
}

// dslStringContinuationMask marks the lines that start inside a multi-line
// string literal. A DSL string keeps its raw newlines, so a line's leading
// whitespace inside a literal is part of its value: re-indenting it would
// rewrite the value the user never edited.
function dslStringContinuationMask(lines: string[]): boolean[] {
  const continues: boolean[] = []
  let inString = false
  for (const line of lines) {
    continues.push(inString)
    for (let index = 0; index < line.length; index += 1) {
      const character = line[index]
      if (inString) {
        if (character === '\\') {
          index += 1
        } else if (character === '"') {
          inString = false
        }
      } else if (character === '#') {
        break // a # comment runs to the end of the line
      } else if (character === '"') {
        inString = true
      }
    }
  }
  return continues
}

export function mutateBuilderRecipeSource(
  source: string,
  recipeName: string | null,
  mutation: (programSource: string) => string,
): string {
  if (!recipeName) return mutation(source)

  const header = findDslBlockHeader(source, 'RECIPE', null, recipeName)
  if (!header) return source

  const closeBrace = findBlockClose(source, header.brace)
  if (closeBrace < 0) return source

  // A comment after the header's brace stays on the header line.
  let bodyStart = header.brace + 1
  const headerLineEnd = source.indexOf('\n', bodyStart)
  if (headerLineEnd >= 0 && headerLineEnd < closeBrace && /^[ \t]*(?:#.*)?\r?$/.test(source.slice(bodyStart, headerLineEnd))) {
    bodyStart = source[headerLineEnd - 1] === '\r' ? headerLineEnd - 1 : headerLineEnd
  }

  const rawBody = source.slice(bodyStart, closeBrace)
  const bodyLines = rawBody
    .replace(/^\r?\n/, '')
    .replace(/\r?\n[ \t]*$/, '')
    .split(/\r?\n/)
  const bodyContinues = dslStringContinuationMask(bodyLines)
  const indents = bodyLines
    .filter((line, index) => line.trim() && !bodyContinues[index])
    .map((line) => line.match(/^[ \t]*/)?.[0].length ?? 0)
  const indentSize = indents.length > 0 ? Math.min(...indents) : 2
  const indent = ' '.repeat(indentSize || 2)
  // Removes up to indentSize of a line's own indentation, never part of its text.
  const dedent = (line: string) => line.slice(Math.min(indentSize, line.match(/^[ \t]*/)![0].length))
  const dedented = bodyLines
    .map((line, index) => (line.trim() && !bodyContinues[index] ? dedent(line) : line))
    .join('\n')
  const mutated = mutation(dedented).trim()
  const mutatedLines = mutated ? mutated.split('\n') : []
  const mutatedContinues = dslStringContinuationMask(mutatedLines)
  const reindented = mutatedLines
    .map((line, index) => (line && !mutatedContinues[index] ? `${indent}${line}` : line))
    .join('\n')

  return `${source.slice(0, bodyStart)}\n${reindented}\n${source.slice(closeBrace)}`
}

export function summarizeBuilderRoutingScopes(
  ast: ASTProgram | null,
  symbols: SymbolTable | null,
  dslSource = '',
) {
  const programs = ast
    ? [
        ast,
        ...(ast.recipes ?? [])
          .map((recipe) => recipe.program)
          .filter((program): program is ASTProgram => Boolean(program)),
      ]
    : []
  const sum = (count: (program: ASTProgram) => number) =>
    programs.reduce((total, program) => total + count(program), 0)
  const sourceCount = (pattern: RegExp) => dslSource.match(pattern)?.length ?? 0
  const astSignalCount = sum((program) => program.signals?.length ?? 0)
  const astRouteCount = sum((program) => program.routes?.length ?? 0)
  const astPluginCount = sum((program) => program.plugins?.length ?? 0)

  return {
    signalCount: astSignalCount || symbols?.signals?.length || sourceCount(/^\s*SIGNAL\s+/gm),
    projectionPartitionCount:
      sum((program) => program.projectionPartitions?.length ?? 0) ||
      sourceCount(/^\s*PROJECTION\s+partition\s+/gm),
    projectionScoreCount:
      sum((program) => program.projectionScores?.length ?? 0) ||
      sourceCount(/^\s*PROJECTION\s+score\s+/gm),
    projectionMappingCount:
      sum((program) => program.projectionMappings?.length ?? 0) ||
      sourceCount(/^\s*PROJECTION\s+mapping\s+/gm),
    routeCount: astRouteCount || symbols?.routes?.length || sourceCount(/^\s*ROUTE\s+/gm),
    pluginCount: astPluginCount || symbols?.plugins?.length || sourceCount(/^\s*PLUGIN\s+/gm),
    recipeCount: ast?.recipes?.length || sourceCount(/^\s*RECIPE\s+/gm),
    entrypointCount: ast?.entrypoints?.length || sourceCount(/^\s*ENTRYPOINT\s*\{/gm),
  }
}
