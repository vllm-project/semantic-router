#!/usr/bin/env node
// Writes the synthetic fleet-scale router config (src/testing/largeRouterConfig.ts) as YAML for a local dashboard
// backend, to see the dashboard at scale without real data:
//
//   node scripts/write-large-config-fixture.mjs <out.yaml> [recipes]
//   go run ./dashboard/backend -config <out.yaml> -readonly ...
//
// JSON is valid YAML, so the file is the config as JSON.
import { writeFileSync } from 'node:fs'
import { buildLargeRouterConfig, largeConfigTotals } from '../src/testing/largeRouterConfig.ts'

const [out, recipes] = process.argv.slice(2)
if (!out) {
  console.error('usage: node scripts/write-large-config-fixture.mjs <out.yaml> [recipes]')
  process.exit(2)
}
const config = buildLargeRouterConfig({ recipes: recipes ? Number(recipes) : undefined })
const body = JSON.stringify(config, null, 1)
writeFileSync(out, body)
console.log(`${out}: ${(body.length / 1024 / 1024).toFixed(2)} MB`, largeConfigTotals(config))
