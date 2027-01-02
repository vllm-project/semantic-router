import type * as monacoNs from 'monaco-editor'
import { describe, expect, it } from 'vitest'

import type { Diagnostic, QuickFix } from '@/types/dsl'
import { createCodeActionProvider } from './dslLanguage'
import { applyQuickFix, positionAt } from './dslQuickFix'

const source = '# 😀\r\nROUTE "😀" { PRIORITY -5 }\r\n'
const fixOf = (text: string, newText: string, from = 0): QuickFix => {
  const start = source.indexOf(text, from)
  return { description: 'Fix', newText, target: { start, end: start + text.length, text } }
}
const fix = fixOf('-5', '0')

describe('applyQuickFix', () => {
  it('replaces the target and nothing else', () => {
    expect(applyQuickFix(source, source, fix)).toBe('# 😀\r\nROUTE "😀" { PRIORITY 0 }\r\n')
  })

  it('inserts at an empty target', () => {
    const at = source.indexOf('PRIORITY')
    const insert = { ...fix, newText: 'TIER 1 ', target: { start: at, end: at, text: '' } }
    expect(applyQuickFix(source, source, insert)).toContain('{ TIER 1 PRIORITY -5 }')
  })

  it.each([
    ['the source changed elsewhere', `${source}\n`, source, fix],
    [
      'the same text now belongs to something else',
      source.replace('PRIORITY', 'PRIORITX'),
      source,
      fix,
    ],
    ['the target was deleted', '', source, fix],
    ['the fix has no target', source, source, { description: 'Fix', newText: '0' }],
    ['the text is not where the target says', source, source, fixOf('5 }', '0', 99)],
    ['the range is reversed', source, source, { ...fix, target: { start: 5, end: 4, text: '' } }],
  ])('refuses when %s', (_, current, checked, refused) => {
    expect(applyQuickFix(current, checked, refused)).toBeNull()
  })
})

it('counts lines and columns as Monaco does', () => {
  expect(positionAt(source, fix.target!.start)).toEqual({ lineNumber: 2, column: 23 })
  expect(positionAt('a\rb\nc\r\nd', 7)).toEqual({ lineNumber: 4, column: 1 })
  expect(positionAt('', 0)).toEqual({ lineNumber: 1, column: 1 })
})

describe('the code editor quick fix', () => {
  const diagnostic: Diagnostic = {
    level: 'constraint',
    message: 'priority must be >= 0',
    line: 2,
    column: 1,
    fixes: [fix],
  }
  const actionsFor = (diagnostics: Diagnostic[], text = source) => {
    const provider = createCodeActionProvider(
      {} as typeof monacoNs,
      () => diagnostics,
      () => source,
    )
    const model = { uri: {}, getVersionId: () => 7, getValue: () => text }
    const markers = diagnostics.map(({ line, column, message }) => ({
      startLineNumber: line,
      startColumn: column,
      message,
    }))
    const list = provider.provideCodeActions(
      model as unknown as monacoNs.editor.ITextModel,
      {} as monacoNs.Range,
      { markers } as unknown as monacoNs.languages.CodeActionContext,
      {} as monacoNs.CancellationToken,
    ) as monacoNs.languages.CodeActionList
    return list.actions.map(
      (action) => (action.edit!.edits[0] as monacoNs.languages.IWorkspaceTextEdit).textEdit,
    )
  }
  const edit = {
    range: { startLineNumber: 2, startColumn: 23, endLineNumber: 2, endColumn: 25 },
    text: '0',
  }

  it('edits the target, not the word at the diagnostic', () => {
    expect(actionsFor([diagnostic])).toEqual([edit])
  })

  it('works when Monaco made the line breaks uniform', () => {
    expect(actionsFor([diagnostic], source.replace(/\r\n/g, '\n'))).toEqual([edit])
  })

  it('offers each of two equal diagnostics its own target, and one target once', () => {
    const other = { ...diagnostic, fixes: [fixOf('PRIORITY', 'TIER')] }
    expect(actionsFor([diagnostic, other, diagnostic]).map(({ text }) => text)).toEqual([
      '0',
      'TIER',
    ])
  })

  it('offers nothing for an edited source or a fix without a target', () => {
    expect(actionsFor([diagnostic], `${source} `)).toEqual([])
    expect(actionsFor([{ ...diagnostic, fixes: [{ description: 'Fix', newText: '' }] }])).toEqual(
      [],
    )
  })
})
