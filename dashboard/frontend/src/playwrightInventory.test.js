import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'
import { expect, it } from 'vitest'

const frontend = fileURLToPath(new URL('../', import.meta.url))
const e2eDir = fs.realpathSync(path.join(frontend, 'e2e'))
const liveDeploymentSpecs = new Set([
  'evaluation/sr-bench-live.spec.ts',
  'evaluation/sr-bench-lifecycle.spec.ts',
  'recipe-setup-live.spec.ts',
])

function toPosixPath(filePath) {
  return filePath.split(path.sep).join('/').replace(/\\/g, '/')
}

function normalizeSuiteFile(rootDir, filePath) {
  const normalized = filePath.replace(/\\/g, '/')
  const resolved = path.isAbsolute(normalized)
    ? fs.realpathSync(normalized)
    : path.resolve(rootDir, normalized)
  return toPosixPath(path.relative(e2eDir, resolved))
}

function collectSpecFiles(dir) {
  const files = new Set()
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      for (const nested of collectSpecFiles(fullPath)) files.add(nested)
    } else if (entry.name.endsWith('.spec.ts')) {
      files.add(toPosixPath(path.relative(e2eDir, fullPath)))
    }
  }
  return files
}

function inventoryFiles(config, filter = 'e2e/evaluation') {
  const args = [path.join(frontend, 'node_modules/@playwright/test/cli.js'), 'test']
  if (filter) args.push(filter)
  args.push('--config', config, '--list', '--reporter=json')
  const output = execFileSync(process.execPath, args, {
    cwd: frontend,
    encoding: 'utf8',
    timeout: 15000,
    env: {
      ...process.env,
      SR_BENCH_LIVE_PLAN: '',
      SR_BENCH_LIFECYCLE_PLAN: '',
    },
  })
  const report = JSON.parse(output)
  const rootDir = report.config?.rootDir ? fs.realpathSync(report.config.rootDir) : e2eDir
  const files = new Set()
  function visit(suite) {
    if (suite.file) files.add(normalizeSuiteFile(rootDir, suite.file))
    suite.suites?.forEach(visit)
  }
  report.suites.forEach(visit)
  return files
}

it('keeps real deployment acceptance out of fixture CI and in dedicated inventories', () => {
  const fixture = inventoryFiles('playwright.config.ts')
  expect(fixture.has('evaluation/sr-bench.spec.ts')).toBe(true)
  expect(fixture.has('evaluation/sr-bench-live.spec.ts')).toBe(false)
  expect(fixture.has('evaluation/sr-bench-lifecycle.spec.ts')).toBe(false)
  expect(inventoryFiles('playwright.sr-bench-live.config.ts')).toEqual(
    new Set(['evaluation/sr-bench-live.spec.ts']),
  )
  expect(inventoryFiles('playwright.sr-bench-lifecycle.config.ts')).toEqual(
    new Set(['evaluation/sr-bench-lifecycle.spec.ts']),
  )
}, 45000)

it('keeps the live recipe setup run out of fixture CI', () => {
  const fixture = inventoryFiles('playwright.config.ts', 'e2e/recipe-setup')
  expect(fixture.has('recipe-setup.spec.ts')).toBe(true)
  expect(fixture.has('recipe-setup-live.spec.ts')).toBe(false)
  expect(inventoryFiles('playwright.recipe-setup-live.config.ts', 'e2e/recipe-setup')).toEqual(
    new Set(['recipe-setup-live.spec.ts']),
  )
}, 45000)

it('includes every non-live e2e spec in the default fixture CI inventory', () => {
  const allSpecs = collectSpecFiles(e2eDir)
  const expectedFixtureSpecs = new Set(
    [...allSpecs].filter((spec) => !liveDeploymentSpecs.has(spec)),
  )
  const fixture = inventoryFiles('playwright.config.ts', '')
  expect(fixture).toEqual(expectedFixtureSpecs)
  for (const liveSpec of liveDeploymentSpecs) {
    expect(allSpecs.has(liveSpec)).toBe(true)
    expect(fixture.has(liveSpec)).toBe(false)
  }
}, 45000)
