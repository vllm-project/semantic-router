import { describe, expect, it } from 'vitest'

import { findDslBlockHeader, findDslBlockHeaders } from './dslHeaders'

const nameOf = (header: string) => findDslBlockHeaders(`${header} {\n}\n`)[0]?.name

describe('findDslBlockHeaders', () => {
  it('reads each header shape', () => {
    const source = [
      'MODEL m {\n}',
      'SIGNAL keyword k {\n}',
      'PROJECTION score s {\n}',
      'PLUGIN p system_prompt {\n}',
      'ROUTE r (description = "a (b) {c}") {\n}',
      'RECIPE o (description = "x") {\n}',
    ].join('\n')
    expect(
      findDslBlockHeaders(source).map(({ keyword, subType, name }) => [keyword, subType, name]),
    ).toEqual([
      ['MODEL', null, 'm'],
      ['SIGNAL', 'keyword', 'k'],
      ['PROJECTION', 'score', 's'],
      ['PLUGIN', 'system_prompt', 'p'],
      ['ROUTE', null, 'r'],
      ['RECIPE', null, 'o'],
    ])
  })

  it('finds only headers at brace depth 0', () => {
    const source = 'RECIPE o {\n  ROUTE r {\n    MODEL "m"\n  }\n}\nROUTE s {\n}\n'
    expect(findDslBlockHeaders(source).map((header) => header.name)).toEqual(['o', 's'])
  })

  // Valid only with CRLF: in the lexer's string rule, `.` matches \r but not \n.
  it('reads on after a string with a backslash at the end of a CRLF line', () => {
    const source = 'SIGNAL keyword k {\r\n  keywords: ["a \\\r\nb"]\r\n}\r\nROUTE r {\r\n}\r\n'
    expect(findDslBlockHeaders(source).map((header) => header.name)).toEqual(['k', 'r'])
  })

  it('skips strings and comments', () => {
    const source = '# ROUTE a {\nSIGNAL keyword k {\n  keywords: ["\nROUTE b {\n}"]\n}\nROUTE c {\n}\n'
    expect(findDslBlockHeaders(source).map((header) => header.name)).toEqual(['k', 'c'])
  })

  it('does not read a type or name in a header as another keyword', () => {
    const source =
      'PLUGIN ROUTE system_prompt {\n}\nPLUGIN MODEL cache {\n}\nROUTE system_prompt {\n}\n'
    expect(
      findDslBlockHeaders(source).map(({ keyword, subType, name }) => [keyword, subType, name]),
    ).toEqual([
      ['PLUGIN', 'system_prompt', 'ROUTE'],
      ['PLUGIN', 'cache', 'MODEL'],
      ['ROUTE', null, 'system_prompt'],
    ])
  })

  it('needs a whole keyword token', () => {
    expect(findDslBlockHeaders('ROUTES r {\n}\nX.ROUTE r {\n}\n')).toEqual([])
  })

  it.each([
    ['"a\\u00a0b"', 'a\u00a0b'],
    ['"a\\U0001F600"', 'a\u{1F600}'],
    ['"\\xc3\\xa9"', 'é'],
    ['"\\303\\251"', 'é'],
    ['"tab\\there"', 'tab\there'],
    ['"q\\"uote"', 'q"uote'],
    ['"\\ufeffoffice"', '\ufeffoffice'],
    ['"\ufeffoffice"', '\ufeffoffice'],
    // The compiler's JSON has U+FFFD for a byte that is not UTF-8.
    ['"\\xff"', '\ufffd'],
    // Where Go's strconv.Unquote fails, the parser takes the text between the quotes.
    ['"bad\\q"', 'bad\\q'],
    ['"half\\ud800"', 'half\\ud800'],
  ])('unquotes the name %s as the parser does', (written, name) => {
    expect(nameOf(`ROUTE ${written}`)).toBe(name)
  })

  it('reports the name as written', () => {
    const source = '  SIGNAL keyword "a\\u00a0b" {\n}\n'
    const header = findDslBlockHeader(source, 'SIGNAL', 'keyword', 'a\u00a0b')!
    expect(source.slice(header.nameStart, header.nameEnd)).toBe('"a\\u00a0b"')
    expect(header.start).toBe(2)
    expect(source[header.brace]).toBe('{')
  })
})
