import { existsSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { dirname, join, posix, relative, resolve, sep } from 'node:path'

export const DOC_TREES = [
  'website/docs',
  'website/versioned_docs',
  'website/i18n/zh-Hans/docusaurus-plugin-content-docs',
]

const DOC_EXTENSION_RE = /\.(md|mdx)$/i
const URI_SCHEME_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:/
const ASSET_EXTENSION_RE = /\.(png|svg|jpe?g|gif|webp|ico|pdf|ya?ml|json|txt|sh|go|py|ts|tsx|js|jsx|mjs|cjs|css|html|tex|bib|zip|tar|gz)$/i
const FRONTMATTER_RE = /^\uFEFF?---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/
const REFERENCE_DEF_RE = /^([ ]{0,3}\[[^\]]+\]:[ \t]*)(<([^\s>]+)>|([^\s<>]+))(?:[ \t]+|$)/

const toPosix = path => path.split(sep).join('/')
const joinNormalized = (dir, rel) => posix.normalize(dir === '.' ? rel : `${dir}/${rel}`)
const isSafeRel = rel => Boolean(rel) && rel !== '..' && !rel.startsWith('../')

function parseYamlScalar(value) {
  const trimmed = value.trim()
  const quote = trimmed[0]
  if (quote === '\'' || quote === '"') {
    for (let i = 1; i < trimmed.length; i++) {
      if (quote === '"' && trimmed[i] === '\\' && i + 1 < trimmed.length) {
        i += 1
      }
      else if (quote === '\'' && trimmed[i] === '\'' && trimmed[i + 1] === '\'') {
        i += 1
      }
      else if (trimmed[i] === quote) {
        return trimmed.slice(1, i).trim()
      }
    }
  }
  return trimmed.replace(/[ \t]+#.*$/, '').trim()
}

function safeDecode(value) {
  try {
    return decodeURIComponent(value)
  }
  catch {
    return value
  }
}

function splitUrl(url) {
  const match = url.match(/^([^?#]*)(.*)$/)
  return { basePath: match ? match[1] : url, suffix: match ? match[2] : '' }
}

function sortedMarkdownFiles(directory) {
  if (!existsSync(directory)) {
    return []
  }
  return readdirSync(directory, { withFileTypes: true })
    .sort((left, right) => left.name.localeCompare(right.name))
    .flatMap((entry) => {
      const fullPath = join(directory, entry.name)
      if (entry.isDirectory()) {
        return sortedMarkdownFiles(fullPath)
      }
      return entry.isFile() && DOC_EXTENSION_RE.test(entry.name) ? [fullPath] : []
    })
}

export function collectDocFiles(repoRoot, trees = DOC_TREES) {
  return trees.flatMap(tree => sortedMarkdownFiles(resolve(repoRoot, tree)))
}

export function contentRootsFor(repoRoot, filePath) {
  const rel = toPosix(relative(repoRoot, filePath))
  if (rel.startsWith('website/docs/')) {
    return {
      primaryRoot: resolve(repoRoot, 'website/docs'),
      fallbackRoot: null,
      peerRoot: resolve(repoRoot, 'website/i18n/zh-Hans/docusaurus-plugin-content-docs/current'),
      isLocalized: false,
    }
  }
  if (rel.startsWith('website/versioned_docs/')) {
    const version = rel.split('/')[2]
    return {
      primaryRoot: resolve(repoRoot, 'website/versioned_docs', version),
      fallbackRoot: null,
      peerRoot: resolve(repoRoot, 'website/i18n/zh-Hans/docusaurus-plugin-content-docs', version),
      isLocalized: false,
    }
  }
  if (rel.startsWith('website/i18n/zh-Hans/docusaurus-plugin-content-docs/')) {
    const subRoot = rel.split('/')[4]
    const enRoot = subRoot === 'current'
      ? resolve(repoRoot, 'website/docs')
      : resolve(repoRoot, 'website/versioned_docs', subRoot)
    return {
      primaryRoot: resolve(repoRoot, 'website/i18n/zh-Hans/docusaurus-plugin-content-docs', subRoot),
      fallbackRoot: enRoot,
      peerRoot: enRoot,
      isLocalized: true,
    }
  }
  throw new Error(`Unsupported doc file location: ${rel}`)
}

function fileContextFor(repoRoot, filePath) {
  const roots = contentRootsFor(repoRoot, filePath)
  const relFile = toPosix(relative(roots.primaryRoot, filePath))
  return { ...roots, relFile, fileDir: posix.dirname(relFile) }
}

export function extractFrontmatter(text) {
  const match = text.match(FRONTMATTER_RE)
  if (!match) {
    return {}
  }
  const fields = {}
  for (const line of match[1].split(/\r?\n/)) {
    const kv = line.match(/^(slug|id)\s*:\s*(.+?)\s*$/)
    if (kv) {
      fields[kv[1]] = parseYamlScalar(kv[2])
    }
  }
  return fields
}

function buildSlugIndex(rootDir) {
  const index = new Map()
  for (const file of sortedMarkdownFiles(rootDir)) {
    const fm = extractFrontmatter(readFileSync(file, 'utf8'))
    if (!fm.slug && !fm.id) {
      continue
    }
    const rel = toPosix(relative(rootDir, file))
    const relDir = posix.dirname(rel)
    if (fm.slug) {
      const key = (fm.slug.startsWith('/') ? posix.normalize(fm.slug.slice(1)) : joinNormalized(relDir, fm.slug))
        .replace(/^\/+|\/+$/g, '')
      if (isSafeRel(key)) {
        index.set(key, rel)
      }
    }
    if (fm.id) {
      const key = joinNormalized(relDir, fm.id).replace(/^\/+|\/+$/g, '')
      if (isSafeRel(key) && !index.has(key)) {
        index.set(key, rel)
      }
    }
  }
  return index
}

function isEscaped(text, index) {
  let backslashes = 0
  for (let i = index - 1; i >= 0 && text[i] === '\\'; i--) {
    backslashes += 1
  }
  return backslashes % 2 === 1
}

function isBlankLineAfterNewline(text, nlIdx) {
  let next = nlIdx + 1
  while (next < text.length && (text[next] === ' ' || text[next] === '\t' || text[next] === '\r')) {
    next += 1
  }
  return text[next] === '\n'
}

function lineForOffset(lineStarts, offset) {
  let low = 0
  let high = lineStarts.length - 1
  while (low <= high) {
    const mid = (low + high) >> 1
    if (lineStarts[mid] <= offset) {
      low = mid + 1
    }
    else {
      high = mid - 1
    }
  }
  return high + 1
}

function buildMasks(text) {
  const masked = new Uint8Array(text.length)
  const fencedLines = new Set()
  const fmMatch = text.match(FRONTMATTER_RE)
  let lineIndex = 1
  let offset = 0

  if (fmMatch) {
    masked.fill(1, 0, fmMatch[0].length)
    for (let i = 0; i < fmMatch[0].length; i++) {
      if (text[i] === '\n') {
        fencedLines.add(lineIndex++)
      }
    }
    offset = fmMatch[0].length
  }

  const lineInfos = text.slice(offset).split('\n').map((rawLine, idx) => {
    const start = offset
    const end = start + rawLine.length
    offset = end + 1
    const trimmed = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine
    const bqMatch = trimmed.match(/^((?:[ ]{0,3}>[ ]?)*)(.*)$/s)
    return {
      start,
      end,
      lineNo: lineIndex + idx,
      bqDepth: (bqMatch[1].match(/>/g) || []).length,
      rest: bqMatch[2],
    }
  })

  for (let idx = 0; idx < lineInfos.length; idx++) {
    const entry = lineInfos[idx]
    const openMatch = entry.rest.match(/^[ \t]*(`{3,}|~{3,})(.*)$/)
    if (!openMatch || (openMatch[1][0] === '`' && openMatch[2].includes('`'))) {
      continue
    }
    const marker = openMatch[1]
    const closeRe = new RegExp(`^[ \\t]*${marker[0]}{${marker.length},}[ \\t]*$`)
    let closeIdx = -1
    for (let look = idx + 1; look < lineInfos.length; look++) {
      const candidate = lineInfos[look]
      if (candidate.bqDepth !== entry.bqDepth) {
        if (entry.bqDepth > 0 && candidate.bqDepth < entry.bqDepth) {
          break
        }
        continue
      }
      if (closeRe.test(candidate.rest)) {
        closeIdx = look
        break
      }
    }
    // Ignore unclosed fences so they cannot mask the remainder of the document.
    if (closeIdx !== -1) {
      masked.fill(1, entry.start, lineInfos[closeIdx].end)
      for (let k = idx; k <= closeIdx; k++) {
        fencedLines.add(lineInfos[k].lineNo)
      }
      idx = closeIdx
    }
  }

  for (let i = 0; i < text.length; i++) {
    if (masked[i] || text[i] !== '`' || isEscaped(text, i)) {
      continue
    }
    let openLen = 1
    while (text[i + openLen] === '`') {
      openLen += 1
    }
    let cursor = i + openLen
    let foundClose = -1
    while (cursor < text.length && !masked[cursor]) {
      if (text[cursor] === '\n' && isBlankLineAfterNewline(text, cursor)) {
        break
      }
      if (text[cursor] === '`') {
        let runLen = 1
        while (text[cursor + runLen] === '`') {
          runLen += 1
        }
        if (runLen === openLen) {
          foundClose = cursor + runLen
          break
        }
        cursor += runLen
        continue
      }
      cursor += 1
    }
    if (foundClose !== -1) {
      masked.fill(1, i, foundClose)
      i = foundClose - 1
    }
    else {
      i += openLen - 1
    }
  }

  return { masked, fencedLines }
}

function findMatchingOpenBracket(text, masked, closeIdx) {
  let depth = 0
  for (let j = closeIdx - 1; j >= 0; j--) {
    if (masked[j] || isEscaped(text, j)) {
      continue
    }
    if (text[j] === ']') {
      depth += 1
    }
    else if (text[j] === '[') {
      if (depth === 0) {
        return /\r?\n[ \t]*\r?\n/.test(text.slice(j, closeIdx)) ? -1 : j
      }
      depth -= 1
    }
  }
  return -1
}

function parseLinkDestination(text, openParenIdx) {
  let p = openParenIdx + 1
  while (p < text.length && ' \t\r\n'.includes(text[p])) {
    p += 1
  }
  if (p >= text.length) {
    return null
  }

  let destStart = p
  let cursor = p
  if (text[p] === '<') {
    destStart = p + 1
    cursor = destStart
    while (cursor < text.length && !'>\r\n'.includes(text[cursor])) {
      cursor += 1
    }
    if (text[cursor] !== '>') {
      return null
    }
  }
  else {
    for (let depth = 0; cursor < text.length; cursor++) {
      const ch = text[cursor]
      if (ch === '\\' && cursor + 1 < text.length) {
        cursor += 1
      }
      else if (ch === '(') {
        depth += 1
      }
      else if (ch === ')') {
        if (depth === 0) {
          break
        }
        depth -= 1
      }
      else if (' \t\r\n'.includes(ch)) {
        break
      }
    }
  }

  const destEnd = cursor
  if (destEnd <= destStart) {
    return null
  }
  if (text[p] === '<') {
    cursor += 1
  }

  while (cursor < text.length && ' \t\r\n'.includes(text[cursor])) {
    if (text[cursor] === '\n' && isBlankLineAfterNewline(text, cursor)) {
      return null
    }
    cursor += 1
  }
  if (text[cursor] === ')') {
    return { start: destStart, end: destEnd, url: text.slice(destStart, destEnd) }
  }

  const opener = text[cursor]
  if (opener !== '"' && opener !== '\'' && opener !== '(') {
    return null
  }
  const closer = opener === '(' ? ')' : opener
  let closedTitle = false
  for (cursor += 1; cursor < text.length; cursor++) {
    const ch = text[cursor]
    if (ch === '\\' && cursor + 1 < text.length) {
      cursor += 1
    }
    else if (ch === closer) {
      cursor += 1
      closedTitle = true
      break
    }
    else if ((opener === '(' && ch === '(') || (ch === '\n' && isBlankLineAfterNewline(text, cursor))) {
      return null
    }
  }
  if (!closedTitle) {
    return null
  }

  while (cursor < text.length && ' \t\r\n'.includes(text[cursor])) {
    if (text[cursor] === '\n' && isBlankLineAfterNewline(text, cursor)) {
      return null
    }
    cursor += 1
  }
  return text[cursor] === ')' ? { start: destStart, end: destEnd, url: text.slice(destStart, destEnd) } : null
}

export function findDocLinksInText(text) {
  const { masked, fencedLines } = buildMasks(text)
  const lineStarts = [0]
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '\n') {
      lineStarts.push(i + 1)
    }
  }

  const links = []
  for (let i = 0; i < text.length - 1; i++) {
    if (masked[i] || text[i] !== ']' || isEscaped(text, i) || masked[i + 1] || text[i + 1] !== '(') {
      continue
    }
    const openBracket = findMatchingOpenBracket(text, masked, i)
    if (openBracket === -1 || (openBracket > 0 && text[openBracket - 1] === '!' && !isEscaped(text, openBracket - 1))) {
      continue
    }
    const parsed = parseLinkDestination(text, i + 1)
    if (parsed) {
      links.push({ ...parsed, line: lineForOffset(lineStarts, parsed.start) })
    }
  }

  // Reference-style link definitions outside fenced blocks and not interrupting paragraphs.
  let lineOffset = 0
  let prevLineAllowsRefDef = true
  text.split('\n').forEach((rawLine, idx) => {
    const lineNo = idx + 1
    const trimmed = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine
    const defMatch = !fencedLines.has(lineNo) && prevLineAllowsRefDef ? trimmed.match(REFERENCE_DEF_RE) : null
    if (defMatch) {
      const rawUrl = defMatch[3] || defMatch[4]
      const start = lineOffset + defMatch[1].length + (defMatch[3] ? 1 : 0)
      links.push({ start, end: start + rawUrl.length, url: rawUrl, line: lineNo })
      prevLineAllowsRefDef = true
    }
    else {
      prevLineAllowsRefDef = fencedLines.has(lineNo)
        || trimmed.trim() === ''
        || /^[ ]{0,3}#{1,6}(?:[ \t]|$)/.test(trimmed)
    }
    lineOffset += rawLine.length + 1
  })

  return links.sort((left, right) => left.start - right.start)
}

export function isExtensionlessRelativeDocLink(url, options = {}) {
  if (!url || URI_SCHEME_RE.test(url) || url.startsWith('#') || url.startsWith('/')) {
    return false
  }
  const { basePath } = splitUrl(url)
  if (!basePath || DOC_EXTENSION_RE.test(basePath)) {
    return false
  }
  if (options.filePath) {
    const decoded = safeDecode(basePath)
    if (posix.extname(decoded)) {
      const targetStat = statSync(resolve(dirname(options.filePath), decoded), { throwIfNoEntry: false })
      return !targetStat?.isFile()
    }
    return true
  }
  return !ASSET_EXTENSION_RE.test(basePath)
}

function docTargetExists(primaryRoot, fallbackRoot, relTarget) {
  return isSafeRel(relTarget) && (
    existsSync(join(primaryRoot, relTarget))
    || Boolean(fallbackRoot && existsSync(join(fallbackRoot, relTarget)))
  )
}

export function crossesLocaleBoundary({ primaryRoot, peerRoot, isLocalized, relFile, targetRel }) {
  if (isLocalized) {
    return !existsSync(join(primaryRoot, targetRel))
  }
  return Boolean(peerRoot && !existsSync(join(peerRoot, relFile)) && existsSync(join(peerRoot, targetRel)))
}

function formatResolvedLink({ primaryRoot, fileDir, targetRel, suffix, crossBoundary }) {
  if (crossBoundary) {
    const encoded = targetRel.replaceAll(' ', '%20')
    const shadow = fileDir === '.' ? targetRel : joinNormalized(fileDir, targetRel)
    return shadow !== targetRel && existsSync(join(primaryRoot, shadow))
      ? `/${encoded}${suffix}`
      : `${encoded}${suffix}`
  }
  const rel = posix.relative(fileDir, targetRel)
  const prefixed = rel.startsWith('./') || rel.startsWith('../') ? rel : `./${rel}`
  return `${prefixed.replaceAll(' ', '%20')}${suffix}`
}

function findTargetRel({ baseDirs, cleanBase, primaryRoot, fallbackRoot, slugCache }) {
  for (const baseDir of baseDirs) {
    const base = joinNormalized(baseDir, cleanBase)
    if (base !== '.' && !isSafeRel(base)) {
      continue
    }
    const candidates = base === '.'
      ? ['index.md', 'index.mdx', 'README.md']
      : [`${base}.md`, `${base}.mdx`, `${base}/index.md`, `${base}/index.mdx`, `${base}/README.md`, `${base}/${posix.basename(base)}.md`]
    const hit = candidates.find(candidate => docTargetExists(primaryRoot, fallbackRoot, candidate))
    if (hit) {
      return hit
    }

    const key = base === '.' ? '' : base.replace(/^\/+|\/+$/g, '')
    if (!key) {
      continue
    }
    for (const root of [primaryRoot, fallbackRoot]) {
      if (!root) {
        continue
      }
      if (!slugCache.has(root)) {
        slugCache.set(root, buildSlugIndex(root))
      }
      const target = slugCache.get(root).get(key)
      if (target) {
        return target
      }
    }
  }
  return null
}

export function resolveDocLink({ repoRoot, filePath, url, sourceFrontmatter, slugCache, fileContext }) {
  const { basePath, suffix } = splitUrl(url)
  const cleanBase = safeDecode(basePath).replace(/\/+$/, '') || '.'
  const ctx = fileContext || fileContextFor(repoRoot, filePath)
  const baseDirs = [ctx.fileDir]
  if (sourceFrontmatter?.slug) {
    const slug = sourceFrontmatter.slug
    const slugDir = posix.dirname(slug.startsWith('/') ? posix.normalize(slug.slice(1)) : joinNormalized(ctx.fileDir, slug))
    if (slugDir !== ctx.fileDir && !slugDir.startsWith('..')) {
      baseDirs.unshift(slugDir)
    }
  }

  const targetRel = findTargetRel({ ...ctx, baseDirs, cleanBase, slugCache })
  if (!targetRel) {
    return null
  }
  return formatResolvedLink({
    ...ctx,
    targetRel,
    suffix,
    crossBoundary: crossesLocaleBoundary({ ...ctx, targetRel }),
  })
}

function findCrossLocaleMarkdownLink({ repoRoot, filePath, url, fileContext }) {
  if (!url || URI_SCHEME_RE.test(url) || url.startsWith('#') || url.startsWith('/')) {
    return null
  }
  const { basePath, suffix } = splitUrl(url)
  if (!DOC_EXTENSION_RE.test(basePath)) {
    return null
  }

  const ctx = fileContext || fileContextFor(repoRoot, filePath)
  const decodedBase = safeDecode(basePath)
  let targetRel = null
  if (decodedBase.startsWith('./') || decodedBase.startsWith('../')) {
    targetRel = joinNormalized(ctx.fileDir, decodedBase)
  }
  else if (ctx.fileDir !== '.') {
    // Docusaurus resolves bare links in fileDir before docs root; flag if sibling-resolved across locales.
    const sibling = joinNormalized(ctx.fileDir, decodedBase)
    if (docTargetExists(ctx.primaryRoot, ctx.fallbackRoot, sibling)) {
      targetRel = sibling
    }
  }

  if (!docTargetExists(ctx.primaryRoot, ctx.fallbackRoot, targetRel) || !crossesLocaleBoundary({ ...ctx, targetRel })) {
    return null
  }
  return formatResolvedLink({ ...ctx, targetRel, suffix, crossBoundary: true })
}

export function checkDocLinks({ repoRoot, trees = DOC_TREES, fix = false }) {
  const files = collectDocFiles(repoRoot, trees)
  const slugCache = new Map()
  const findings = []
  const unresolved = []
  let rewrittenCount = 0
  let updatedFiles = 0

  for (const filePath of files) {
    const text = readFileSync(filePath, 'utf8')
    const relFile = toPosix(relative(repoRoot, filePath))
    const sourceFrontmatter = extractFrontmatter(text)
    const fileContext = fileContextFor(repoRoot, filePath)
    const edits = []

    for (const link of findDocLinksInText(text)) {
      if (!isExtensionlessRelativeDocLink(link.url, { filePath })) {
        const crossResolved = findCrossLocaleMarkdownLink({ repoRoot, filePath, url: link.url, fileContext })
        if (crossResolved) {
          findings.push({
            kind: 'cross-locale',
            file: relFile,
            line: link.line,
            url: link.url,
            resolved: crossResolved,
            message: `${relFile}:${link.line}: cross-locale relative doc link "${link.url}" fails in localized builds — use docs-root-relative path "${crossResolved}"`,
          })
          if (fix) {
            edits.push({ start: link.start, end: link.end, replacement: crossResolved })
          }
        }
        continue
      }

      const resolved = resolveDocLink({ repoRoot, filePath, url: link.url, sourceFrontmatter, slugCache, fileContext })
      const hint = resolved ? `(e.g. "${resolved}")` : '(target could not be resolved automatically)'
      const message = `${relFile}:${link.line}: extensionless relative doc link "${link.url}" — link the .md file ${hint}`
      findings.push({ kind: 'extensionless', file: relFile, line: link.line, url: link.url, resolved, message })

      if (resolved && fix) {
        edits.push({ start: link.start, end: link.end, replacement: resolved })
      }
      else if (!resolved) {
        unresolved.push({ kind: 'extensionless', file: relFile, line: link.line, url: link.url, message })
      }
    }

    if (fix && edits.length > 0) {
      let next = text
      for (const edit of edits.sort((left, right) => right.start - left.start)) {
        next = `${next.slice(0, edit.start)}${edit.replacement}${next.slice(edit.end)}`
      }
      if (next !== text) {
        writeFileSync(filePath, next, 'utf8')
        rewrittenCount += edits.length
        updatedFiles += 1
      }
    }
  }

  return { fileCount: files.length, findings, unresolved, rewrittenCount, updatedFiles }
}
