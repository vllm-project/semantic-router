import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { test } from 'node:test'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const repositoryRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../../..')
const siteDir = resolve(repositoryRoot, 'website')
const schemaPath = resolve(repositoryRoot, 'src/semantic-router/pkg/configschema/router-config-v0.5.schema.json')
const pluginPath = resolve(siteDir, 'src/plugins/configSchema.ts')
const pluginJavaScript = ts.transpileModule(readFileSync(pluginPath, 'utf8'), {
  compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2020 },
  fileName: pluginPath,
}).outputText
const plugin = await import(
  `data:text/javascript;base64,${Buffer.from(pluginJavaScript).toString('base64')}`,
)

const siteUrl = /const siteUrl = '([^']+)'/.exec(
  readFileSync(resolve(siteDir, 'docusaurus.config.ts'), 'utf8'),
)[1]
const contextFor = currentLocale => ({
  siteDir,
  siteConfig: { url: siteUrl },
  i18n: { currentLocale, defaultLocale: 'en' },
})

test('the build serves the config schema at the address its $id names', async () => {
  const schema = readFileSync(schemaPath, 'utf8')
  const outDir = mkdtempSync(join(tmpdir(), 'config-schema-'))
  try {
    await plugin.default(contextFor('en')).postBuild({ outDir })
    const served = new URL(JSON.parse(schema).$id).pathname
    assert.equal(readFileSync(join(outDir, served), 'utf8'), schema)
  }
  finally {
    rmSync(outDir, { recursive: true, force: true })
  }
})

test('a translated locale does not carry a second copy of the schema', async () => {
  const outDir = mkdtempSync(join(tmpdir(), 'config-schema-'))
  try {
    await plugin.default(contextFor('zh-Hans')).postBuild({ outDir })
    assert.equal(existsSync(join(outDir, 'schemas')), false)
  }
  finally {
    rmSync(outDir, { recursive: true, force: true })
  }
})

test('a schema whose $id is on another host fails the build', () => {
  const sourceDir = mkdtempSync(join(tmpdir(), 'config-schema-'))
  try {
    writeFileSync(
      join(sourceDir, 'router-config-v9.9.schema.json'),
      JSON.stringify({ $id: 'https://example.com/schemas/router-config-v9.9.schema.json' }),
    )
    assert.throws(() => plugin.publishedConfigSchemas(sourceDir, siteUrl), /is not on/)
  }
  finally {
    rmSync(sourceDir, { recursive: true, force: true })
  }
})
