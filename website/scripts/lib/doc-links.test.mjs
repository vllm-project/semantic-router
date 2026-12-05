import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import {
  checkDocLinks,
  findDocLinksInText,
  isExtensionlessRelativeDocLink,
} from './doc-links.mjs'

function writeDoc(root, relPath, content) {
  const fullPath = join(root, relPath)
  mkdirSync(dirname(fullPath), { recursive: true })
  writeFileSync(fullPath, content, 'utf8')
}

test('rewrites relative extensionless links across direct, nested, index, mdx, and slug targets', () => {
  const root = mkdtempSync(join(tmpdir(), 'doc-links-resolve-'))
  writeDoc(root, 'website/docs/api/apiserver.md', [
    'See [Router](./router), [OpenAPI](./openapi), and [Replay](./router#router-replay).',
    'Also [Install](../installation/gateway-modes?tab=k8s#identity-headers "Gateway Modes").',
    'And [Cases](overview/use-cases), [Bench](../benchmarking/sr-bench/), and [System One](../system-one/overview).',
    'Version intro [Install](installation) and [Multiline\nLabel](protocol-compatibility).',
    'Inline code label [`x-vsr-trace`](./headers) works too.',
  ].join('\n'))
  writeDoc(root, 'website/docs/api/router.md', '# Router\n')
  writeDoc(root, 'website/docs/api/openapi.mdx', '# OpenAPI\n')
  writeDoc(root, 'website/docs/api/headers.md', '# Headers\n')
  writeDoc(root, 'website/docs/api/overview/use-cases.md', '# Cases\n')
  writeDoc(root, 'website/docs/api/installation/installation.md', '# Install\n')
  writeDoc(root, 'website/docs/api/protocol-compatibility.md', '# Compat\n')
  writeDoc(root, 'website/docs/installation/gateway-modes.md', '# Gateway\n')
  writeDoc(root, 'website/docs/benchmarking/sr-bench/index.md', '# Bench\n')
  writeDoc(root, 'website/docs/system-one/get-started/overview.md', '---\nslug: /system-one/overview\n---\n\n# System One\n')

  const checkResult = checkDocLinks({ repoRoot: root, fix: false })
  assert.equal(checkResult.findings.length, 10)
  for (const finding of checkResult.findings) {
    assert.match(finding.message, /link the \.md file/)
  }

  const fixResult = checkDocLinks({ repoRoot: root, fix: true })
  assert.equal(fixResult.rewrittenCount, 10)
  assert.equal(fixResult.unresolved.length, 0)

  const updated = readFileSync(join(root, 'website/docs/api/apiserver.md'), 'utf8')
  assert.equal(updated, [
    'See [Router](./router.md), [OpenAPI](./openapi.mdx), and [Replay](./router.md#router-replay).',
    'Also [Install](../installation/gateway-modes.md?tab=k8s#identity-headers "Gateway Modes").',
    'And [Cases](./overview/use-cases.md), [Bench](../benchmarking/sr-bench/index.md), and [System One](../system-one/get-started/overview.md).',
    'Version intro [Install](./installation/installation.md) and [Multiline\nLabel](./protocol-compatibility.md).',
    'Inline code label [`x-vsr-trace`](./headers.md) works too.',
  ].join('\n'))

  const afterFix = checkDocLinks({ repoRoot: root, fix: false })
  assert.equal(afterFix.findings.length, 0)
})

test('resolves parent directory links via .. and ../ after normalization', () => {
  const root = mkdtempSync(join(tmpdir(), 'doc-links-parent-'))
  writeDoc(root, 'website/docs/installation/installation.md', '# Install\n')
  writeDoc(
    root,
    'website/docs/installation/k8s/istio.md',
    'Back to [Installation](..) or [Parent](../).\n',
  )

  const result = checkDocLinks({ repoRoot: root, fix: true })
  assert.equal(result.rewrittenCount, 2)
  assert.equal(result.unresolved.length, 0)
  assert.equal(
    readFileSync(join(root, 'website/docs/installation/k8s/istio.md'), 'utf8'),
    'Back to [Installation](../installation.md) or [Parent](../installation.md).\n',
  )
})

test('uses docs-root-relative paths when crossing locale boundaries including bare sibling links and shadowed targets', () => {
  const root = mkdtempSync(join(tmpdir(), 'doc-links-zh-'))
  writeDoc(
    root,
    'website/docs/api/headers.md',
    'See [Session](./session-identification) and [Bare](session-identification.md).\n',
  )
  writeDoc(root, 'website/docs/api/session-identification.md', '# Session\n')
  writeDoc(root, 'website/docs/overview.md', '# Root Overview EN\n')
  writeDoc(root, 'website/versioned_docs/version-v0.4/api/router.md', '# Router\n')
  writeDoc(
    root,
    'website/i18n/zh-Hans/docusaurus-plugin-content-docs/current/api/session-identification.md',
    '# Session ZH\n',
  )
  writeDoc(
    root,
    'website/i18n/zh-Hans/docusaurus-plugin-content-docs/current/api/overview.md',
    '# API Overview ZH\n',
  )
  writeDoc(
    root,
    'website/i18n/zh-Hans/docusaurus-plugin-content-docs/current/api/apiserver.md',
    '# Apiserver ZH\n',
  )
  writeDoc(
    root,
    'website/i18n/zh-Hans/docusaurus-plugin-content-docs/current/api/router.md',
    'See [Headers](../api/headers), [BareHeaders](headers.md), [APIServer](./apiserver), [Sibling](apiserver.md), [HeadersMd](./headers.md), and [Root](../overview).\n',
  )
  writeDoc(
    root,
    'website/i18n/zh-Hans/docusaurus-plugin-content-docs/version-v0.4/intro.md',
    'See [Router](./api/router).\n',
  )

  const checkResult = checkDocLinks({ repoRoot: root, fix: false })
  assert.equal(checkResult.findings.length, 8)
  assert.ok(
    checkResult.findings.some(item => item.message.includes('cross-locale relative doc link "./headers.md"')),
  )
  assert.ok(
    checkResult.findings.some(item => item.message.includes('cross-locale relative doc link "headers.md"')),
  )
  assert.ok(
    checkResult.findings.some(item => item.message.includes('cross-locale relative doc link "session-identification.md"')),
  )

  const result = checkDocLinks({ repoRoot: root, fix: true })
  assert.equal(result.rewrittenCount, 8)
  assert.equal(result.unresolved.length, 0)

  assert.equal(
    readFileSync(join(root, 'website/docs/api/headers.md'), 'utf8'),
    'See [Session](api/session-identification.md) and [Bare](api/session-identification.md).\n',
  )
  assert.equal(
    readFileSync(
      join(root, 'website/i18n/zh-Hans/docusaurus-plugin-content-docs/current/api/router.md'),
      'utf8',
    ),
    'See [Headers](api/headers.md), [BareHeaders](api/headers.md), [APIServer](./apiserver.md), [Sibling](apiserver.md), [HeadersMd](api/headers.md), and [Root](/overview.md).\n',
  )
  assert.equal(
    readFileSync(
      join(root, 'website/i18n/zh-Hans/docusaurus-plugin-content-docs/version-v0.4/intro.md'),
      'utf8',
    ),
    'See [Router](api/router.md).\n',
  )

  const afterFix = checkDocLinks({ repoRoot: root, fix: false })
  assert.equal(afterFix.findings.length, 0)
})

test('handles list-indented, blockquoted, mismatched-indent, and unclosed fences', () => {
  const fencedSample = [
    '1. Step one:',
    '    ```yaml',
    '    [InsideIndented](./ignored)',
    '   ```',
    '',
    '> Blockquote fence:',
    '> ```json',
    '> [InsideBlockquote](./ignored-bq)',
    '> ```',
    '',
    'After [Real](./after-fences).',
  ].join('\n')

  assert.deepEqual(
    findDocLinksInText(fencedSample).map(link => link.url),
    ['./after-fences'],
  )

  const unclosedSample = [
    '```markdown',
    '[FenceWithoutClose](./still-unclosed)',
    '',
    '[AfterUnclosed](./should-be-checked)',
  ].join('\n')

  assert.deepEqual(
    findDocLinksInText(unclosedSample).map(link => link.url),
    ['./still-unclosed', './should-be-checked'],
  )
})

test('skips fenced code blocks, inline code, images, URI schemes, anchors, root paths, and existing assets', () => {
  const sample = [
    '---',
    'title: Example [Ignore](./frontmatter)',
    '---',
    '',
    '```markdown',
    '[Fence](./inside-backtick-fence)',
    '```',
    '',
    '~~~md',
    '[Tilde](./inside-tilde-fence)',
    '~~~',
    '',
    'Inline `[Inline](./inside-code)` and ``[Double](./inside-double)``.',
    'Images ![Diagram](./diagram) and ![Asset](./img.png).',
    '[Web](https://example.com/docs) [Mail](mailto:test@example.com) [Static](pathname:///files/fleet-sim/fleet-sim.tex)',
    '[Anchor](#section) [Root](/docs/api/router) [Image](./logo.svg) [YAML](./config.yaml)',
    '[Done](./already.md) [DoneMdx](./already.mdx)',
  ].join('\n')

  const links = findDocLinksInText(sample)
  const extensionless = links.filter(link => isExtensionlessRelativeDocLink(link.url))
  assert.deepEqual(extensionless, [])
})

test('flags missing relative asset links while exempting asset files that exist on disk', () => {
  const root = mkdtempSync(join(tmpdir(), 'doc-links-assets-'))
  writeDoc(root, 'website/docs/logo.svg', '<svg />\n')
  writeDoc(
    root,
    'website/docs/intro.md',
    'Real [Logo](./logo.svg) and broken [HTML](./missing.html) and [YAML](./missing.yaml).\n',
  )

  const result = checkDocLinks({ repoRoot: root, fix: false })
  assert.equal(result.findings.length, 2)
  assert.deepEqual(
    result.findings.map(item => item.url),
    ['./missing.html', './missing.yaml'],
  )
})

test('leaves unresolvable relative links untouched and reports them clearly', () => {
  const root = mkdtempSync(join(tmpdir(), 'doc-links-unresolved-'))
  const original = 'Broken [Missing](./does-not-exist#part).\n'
  writeDoc(root, 'website/docs/intro.md', original)

  const result = checkDocLinks({ repoRoot: root, fix: true })
  assert.equal(result.rewrittenCount, 0)
  assert.equal(result.unresolved.length, 1)
  assert.match(result.unresolved[0].message, /link the \.md file/)
  assert.equal(readFileSync(join(root, 'website/docs/intro.md'), 'utf8'), original)
})

test('ignores mid-paragraph colon text while catching standalone and CRLF link definitions', () => {
  const root = mkdtempSync(join(tmpdir(), 'doc-links-refdef-'))
  writeDoc(root, 'website/docs/router.md', '# Router\n')
  writeDoc(
    root,
    'website/docs/intro.md',
    'Paragraph line before note:\r\n[note]: wording here\r\n\r\n[ref]: ./router\r\n',
  )

  const result = checkDocLinks({ repoRoot: root, fix: true })
  assert.equal(result.findings.length, 1)
  assert.equal(result.rewrittenCount, 1)
  assert.equal(result.unresolved.length, 0)
  assert.equal(
    readFileSync(join(root, 'website/docs/intro.md'), 'utf8'),
    'Paragraph line before note:\r\n[note]: wording here\r\n\r\n[ref]: ./router.md\r\n',
  )
})

test('handles BOM frontmatter, slug-dir precedence, percent-encoded spaces, and strict localized assets', () => {
  const root = mkdtempSync(join(tmpdir(), 'doc-links-edge-'))
  writeDoc(root, 'website/docs/a/c.md', '# C in A\n')
  writeDoc(root, 'website/docs/x/c.md', '# C in X\n')
  writeDoc(root, 'website/docs/a/my doc.md', '# My Doc\n')
  writeDoc(root, 'website/docs/api/diagram.svg', '<svg />\n')
  writeDoc(
    root,
    'website/docs/a/b.md',
    '\uFEFF---\ntitle: [Ignored](./fm)\nslug: /x/b\n---\n\nSee [C](./c) and [Space](./my%20doc).\n',
  )
  writeDoc(
    root,
    'website/i18n/zh-Hans/docusaurus-plugin-content-docs/current/api/guide.md',
    'Missing localized asset [Diagram](./diagram.svg).\n',
  )

  const result = checkDocLinks({ repoRoot: root, fix: true })
  assert.equal(result.rewrittenCount, 2)
  assert.equal(result.unresolved.length, 1)
  assert.equal(result.unresolved[0].url, './diagram.svg')
  assert.equal(
    readFileSync(join(root, 'website/docs/a/b.md'), 'utf8'),
    '\uFEFF---\ntitle: [Ignored](./fm)\nslug: /x/b\n---\n\nSee [C](../x/c.md) and [Space](./my%20doc.md).\n',
  )
})

test('CLI supports --help and returns exit code 2 for unknown flags', () => {
  const scriptPath = resolve(dirname(fileURLToPath(import.meta.url)), '../check-doc-links.mjs')
  const helpRun = spawnSync(process.execPath, [scriptPath, '--help'], { encoding: 'utf8' })
  assert.equal(helpRun.status, 0)
  assert.match(helpRun.stdout, /^Usage: node website\/scripts\/check-doc-links\.mjs \[--fix\]/)

  const badRun = spawnSync(process.execPath, [scriptPath, '--bogus'], { encoding: 'utf8' })
  assert.equal(badRun.status, 2)
  assert.match(badRun.stderr, /^Usage: node website\/scripts\/check-doc-links\.mjs \[--fix\]/)
})

test('handles Unicode line separators, YAML comments, heading ref-defs, strict titles, unlisted assets, encoded cross-locale links, and route priority', () => {
  const mixedText = [
    'Before\u2028Line\u2029End\rSplit',
    '# Heading',
    '[ref]: ./after-heading',
    'Valid [Quoted](./ok "T") [Single](./ok \'T\') [Paren](./ok (T)) and literal [Bad](./target invalid-title).',
  ].join('\n')
  assert.deepEqual(
    findDocLinksInText(mixedText).map(link => link.url),
    ['./after-heading', './ok', './ok', './ok'],
  )

  const root = mkdtempSync(join(tmpdir(), 'doc-links-hardening-'))
  writeDoc(root, 'website/docs/a/c.md', '# Sibling C in A\n')
  writeDoc(root, 'website/docs/other/target.md', '---\nslug: /x/c # trailing comment\n---\n\n# Route C\n')
  writeDoc(root, 'website/docs/other/d.md', '---\nslug: \'/x/d\' # quoted comment\n---\n\n# Route D\n')
  writeDoc(
    root,
    'website/docs/a/b.md',
    '---\nslug: /x/b\n---\n\nSee [C](./c), [D](./d), [Vid](./clip.mp4), and [NoVid](./missing.mp4).\n',
  )
  writeDoc(root, 'website/docs/a/clip.mp4', 'video-bytes\n')
  writeDoc(root, 'website/docs/api/my doc.md', '# My Doc\n')
  writeDoc(
    root,
    'website/i18n/zh-Hans/docusaurus-plugin-content-docs/current/api/router.md',
    'See [My Doc](./my%20doc.md).\n',
  )

  const result = checkDocLinks({ repoRoot: root, fix: true })
  assert.equal(result.rewrittenCount, 3)
  assert.equal(result.unresolved.length, 1)
  assert.equal(result.unresolved[0].url, './missing.mp4')
  assert.equal(
    readFileSync(join(root, 'website/docs/a/b.md'), 'utf8'),
    '---\nslug: /x/b\n---\n\nSee [C](../other/target.md), [D](../other/d.md), [Vid](./clip.mp4), and [NoVid](./missing.mp4).\n',
  )
  assert.equal(
    readFileSync(
      join(root, 'website/i18n/zh-Hans/docusaurus-plugin-content-docs/current/api/router.md'),
      'utf8',
    ),
    'See [My Doc](api/my%20doc.md).\n',
  )
})
