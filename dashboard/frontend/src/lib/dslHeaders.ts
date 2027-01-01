/**
 * Block headers in DSL source, read with the token rules of the DSL lexer (dslLexer in
 * src/semantic-router/pkg/dsl/parser.go). A header is found only at brace depth 0, outside
 * strings and comments, at any indentation, and its name is compared after unquoting it the way
 * the parser does.
 */

export type DslBlockKeyword = 'MODEL' | 'SIGNAL' | 'ROUTE' | 'PLUGIN' | 'PROJECTION' | 'RECIPE'

export interface DslBlockHeader {
  keyword: DslBlockKeyword
  /** The header's type word: a signal's type, a projection's kind, a plugin's type. */
  subType: string | null
  /** The block's name, unquoted. */
  name: string
  /** The name as written: from nameStart up to nameEnd. */
  nameStart: number
  nameEnd: number
  /** Index of the keyword. */
  start: number
  /** Index of the header's `{`. */
  brace: number
}

type TokenKind = 'comment' | 'space' | 'number' | 'string' | 'ident' | 'punct'

interface Token {
  kind: TokenKind
  text: string
  start: number
}

// In lexer order: the first rule that matches at a position wins, as in participle's simple lexer.
// \s in Go's RE2 is [\t\n\f\r ]. Its . matches \r, as in a string with a backslash at the end of a
// CRLF line; JavaScript's needs the s flag for that. As in findBlockClose, \n then matches too.
const TOKEN_RULES: Array<[TokenKind, RegExp]> = [
  ['comment', /#[^\n]*/y],
  ['space', /[\t\n\f\r ]+/y],
  ['number', /[+-]?[0-9]+(?:\.[0-9]+)?/y],
  ['string', /"(?:[^"\\]|\\.)*"/sy],
  ['punct', /->|→/y],
  ['ident', /[a-zA-Z_][a-zA-Z0-9_\-./]*/y],
]

function* tokenize(src: string): Generator<Token> {
  let index = 0
  while (index < src.length) {
    let token: Token | null = null
    for (const [kind, rule] of TOKEN_RULES) {
      rule.lastIndex = index
      const match = rule.exec(src)
      if (match) {
        token = { kind, text: match[0], start: index }
        break
      }
    }
    if (!token) {
      // An unterminated string runs to the end of the source, as in findBlockClose; any other
      // character the lexer rejects stands alone.
      const text = src[index] === '"' ? src.slice(index) : src[index]
      token = { kind: src[index] === '"' ? 'string' : 'punct', text, start: index }
    }
    yield token
    index += token.text.length
  }
}

const SIMPLE_ESCAPES: Record<string, number> = {
  a: 0x07, b: 0x08, f: 0x0c, n: 0x0a, r: 0x0d, t: 0x09, v: 0x0b, '\\': 0x5c, '"': 0x22,
}

/**
 * The value of a double-quoted Go string literal, as strconv.Unquote reads it, or null where Go
 * rejects it: a raw line break, an unknown escape, a code point that is not a valid rune.
 */
function goUnquote(literal: string): string | null {
  const bytes: number[] = []
  const encoder = new TextEncoder()
  const body = literal.slice(1, -1)
  for (let index = 0; index < body.length; ) {
    const character = body[index]
    if (character === '\n') return null
    if (character !== '\\') {
      const codePoint = body.codePointAt(index)!
      const text = String.fromCodePoint(codePoint)
      bytes.push(...encoder.encode(text))
      index += text.length
      continue
    }
    const escape = body[index + 1]
    if (escape in SIMPLE_ESCAPES) {
      bytes.push(SIMPLE_ESCAPES[escape])
      index += 2
      continue
    }
    const hexLength = escape === 'x' ? 2 : escape === 'u' ? 4 : escape === 'U' ? 8 : 0
    if (hexLength) {
      const digits = body.slice(index + 2, index + 2 + hexLength)
      if (!new RegExp(`^[0-9a-fA-F]{${hexLength}}$`).test(digits)) return null
      const value = parseInt(digits, 16)
      if (escape === 'x') {
        bytes.push(value)
      } else {
        if (value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff)) return null
        bytes.push(...encoder.encode(String.fromCodePoint(value)))
      }
      index += 2 + hexLength
      continue
    }
    const octal = body.slice(index + 1, index + 4)
    if (/^[0-7]{3}$/.test(octal) && parseInt(octal, 8) <= 0xff) {
      bytes.push(parseInt(octal, 8))
      index += 4
      continue
    }
    return null
  }
  // Go keeps a leading U+FEFF, which TextDecoder removes by default.
  return new TextDecoder('utf-8', { ignoreBOM: true }).decode(new Uint8Array(bytes))
}

/** A header name token's value: an identifier as written, a string as the parser unquotes it. */
function dslNameValue(token: Token): string {
  if (token.kind !== 'string') return token.text
  if (token.text.length < 2 || !token.text.endsWith('"')) return token.text
  return goUnquote(token.text) ?? token.text.slice(1, -1)
}

const BLOCK_KEYWORDS = new Set<string>(['MODEL', 'SIGNAL', 'ROUTE', 'PLUGIN', 'PROJECTION', 'RECIPE'])

// Reads the header that starts with the keyword at tokens[at], or returns null when the tokens
// after it do not form one.
function readHeader(tokens: Token[], at: number): DslBlockHeader | null {
  const keyword = tokens[at].text as DslBlockKeyword
  let index = at + 1
  const next = () => tokens[index++]
  const isName = (token: Token | undefined) => token?.kind === 'ident' || token?.kind === 'string'

  let subType: string | null = null
  let nameToken: Token | undefined
  if (keyword === 'SIGNAL' || keyword === 'PROJECTION') {
    const type = next()
    if (type?.kind !== 'ident') return null
    subType = type.text
    nameToken = next()
  } else {
    nameToken = next()
    if (keyword === 'PLUGIN') {
      const type = next()
      if (type?.kind !== 'ident') return null
      subType = type.text
    }
  }
  if (!isName(nameToken)) return null

  let brace = next()
  if ((keyword === 'ROUTE' || keyword === 'RECIPE') && brace?.text === '(') {
    // Header options: ( key = value ... ). Strings in them are single tokens, so a parenthesis
    // or brace in a description is not structural.
    let depth = 1
    while (depth > 0) {
      const token = next()
      if (!token) return null
      if (token.text === '(') depth++
      else if (token.text === ')') depth--
    }
    brace = next()
  }
  if (brace?.text !== '{') return null
  const nameStart = nameToken!.start
  return {
    keyword,
    subType,
    name: dslNameValue(nameToken!),
    nameStart,
    nameEnd: nameStart + nameToken!.text.length,
    start: tokens[at].start,
    brace: brace.start,
  }
}

/** Every block header at brace depth 0 of src, in source order. */
export function findDslBlockHeaders(src: string): DslBlockHeader[] {
  const tokens = [...tokenize(src)].filter((token) => token.kind !== 'comment' && token.kind !== 'space')
  const headers: DslBlockHeader[] = []
  let depth = 0
  for (let index = 0; index < tokens.length; index++) {
    const token = tokens[index]
    if (token.text === '{') depth++
    else if (token.text === '}') depth = Math.max(0, depth - 1)
    else if (depth === 0 && token.kind === 'ident' && BLOCK_KEYWORDS.has(token.text)) {
      const header = readHeader(tokens, index)
      if (header) {
        headers.push(header)
        // Go on at the header's brace: its type or name can be spelled like a keyword.
        while (tokens[index + 1].start < header.brace) index++
      }
    }
  }
  return headers
}

/**
 * The first header of a keyword at brace depth 0. A null subType or name matches any.
 */
export function findDslBlockHeader(
  src: string,
  keyword: DslBlockKeyword,
  subType: string | null,
  name: string | null,
): DslBlockHeader | null {
  return (
    findDslBlockHeaders(src).find(
      (header) =>
        header.keyword === keyword &&
        (subType === null || header.subType === subType) &&
        (name === null || header.name === name),
    ) ?? null
  )
}

/** The last header of a keyword at brace depth 0. */
export function findLastDslBlockHeader(src: string, keyword: DslBlockKeyword): DslBlockHeader | null {
  const headers = findDslBlockHeaders(src).filter((header) => header.keyword === keyword)
  return headers[headers.length - 1] ?? null
}
