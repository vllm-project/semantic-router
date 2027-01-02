import type { QuickFix, QuickFixTarget } from '@/types/dsl'

const LINE_BREAK = /\r\n|\r|\n/

/**
 * The text a fix replaces in the source its diagnostic was reported for, or null when the fix has
 * no target or the source does not hold it there. Such a fix must not be applied.
 */
export function quickFixTarget(checkedSource: string, fix: QuickFix): QuickFixTarget | null {
  const { target } = fix
  if (!target || target.end < target.start) return null
  return checkedSource.slice(target.start, target.end) === target.text ? target : null
}

/**
 * The source with the fix applied, or null when it cannot be applied. The target's offsets only
 * hold for the source the compiler checked, so a source edited since then is left alone.
 */
export function applyQuickFix(source: string, checkedSource: string, fix: QuickFix): string | null {
  const target = source === checkedSource ? quickFixTarget(source, fix) : null
  if (!target) return null
  return source.slice(0, target.start) + fix.newText + source.slice(target.end)
}

/** The editor position, as Monaco counts lines and columns, of an offset in the source. */
export function positionAt(source: string, offset: number): { lineNumber: number; column: number } {
  const lines = source.slice(0, offset).split(LINE_BREAK)
  return { lineNumber: lines.length, column: lines[lines.length - 1].length + 1 }
}

/** Whether two sources are equal but for their line breaks, which Monaco makes uniform. */
export function sameLines(a: string, b: string): boolean {
  return a === b || a.split(LINE_BREAK).join('\n') === b.split(LINE_BREAK).join('\n')
}
