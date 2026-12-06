#!/usr/bin/env node

import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { checkDocLinks } from './lib/doc-links.mjs'

const args = process.argv.slice(2)
if (args.includes('--help') || args.includes('-h')) {
  console.log('Usage: node website/scripts/check-doc-links.mjs [--fix]')
  process.exit(0)
}
const allowedArgs = new Set(['--fix'])
const unknownArgs = args.filter(argument => !allowedArgs.has(argument))
if (unknownArgs.length > 0 || args.length > 1) {
  console.error('Usage: node website/scripts/check-doc-links.mjs [--fix]')
  process.exit(2)
}

const scriptDirectory = dirname(fileURLToPath(import.meta.url))
const repoRoot = resolve(scriptDirectory, '..', '..')
const fix = args.includes('--fix')

const result = checkDocLinks({ repoRoot, fix })

if (fix) {
  console.log(
    `Rewrote ${result.rewrittenCount} relative doc link(s) across ${result.updatedFiles} file(s) (checked ${result.fileCount} files).`,
  )
  if (result.unresolved.length > 0) {
    for (const item of result.unresolved) {
      console.error(item.message)
    }
    console.error(`Found ${result.unresolved.length} unresolved relative doc link(s).`)
    process.exit(1)
  }
  process.exit(0)
}

if (result.findings.length > 0) {
  for (const item of result.findings) {
    console.error(item.message)
  }
  const extensionlessCount = result.findings.filter(item => item.kind === 'extensionless').length
  const crossLocaleCount = result.findings.filter(item => item.kind === 'cross-locale').length
  let guidance = 'Run `node website/scripts/check-doc-links.mjs --fix` or link the .md file directly.'
  if (extensionlessCount === 0) {
    guidance = 'Run `node website/scripts/check-doc-links.mjs --fix` or use docs-root-relative .md paths for cross-locale links.'
  }
  else if (crossLocaleCount > 0) {
    guidance = `Run \`node website/scripts/check-doc-links.mjs --fix\` (${extensionlessCount} extensionless, ${crossLocaleCount} cross-locale).`
  }
  console.error(
    `Found ${result.findings.length} relative doc link issue(s) across ${result.fileCount} files. ${guidance}`,
  )
  process.exit(1)
}

console.log(`Checked ${result.fileCount} doc files: no relative doc link issues found.`)
