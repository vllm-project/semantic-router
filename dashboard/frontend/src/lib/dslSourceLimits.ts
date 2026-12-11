/** The largest source the editor sends, as the server bounds it. */
export const MAX_DSL_SOURCE_BYTES = 8 * 1024 * 1024

/** A draft longer than this is checked on demand, not as it is typed. */
export const LARGE_DSL_SOURCE_CHARS = 256 * 1024

export function isLargeDslSource(source: string): boolean {
  return source.length > LARGE_DSL_SOURCE_CHARS
}
