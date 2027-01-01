#!/usr/bin/env node
// Reports the built dashboard's script weight and checks it against a budget.
//
//   node scripts/bundle-report.mjs [dist] [--json] [--check]
//
// "First load" is what index.html fetches before the first page renders: its
// module entry and every chunk it modulepreloads. Route pages, the editor and
// the graph libraries load later, on demand, and count only toward the total.
import { readFileSync, readdirSync, statSync } from 'node:fs'
import path from 'node:path'
import { gzipSync } from 'node:zlib'

// Gzipped kilobytes. The first load (shell, design system, CSS) was 268 KB at
// 11de6b67 and 246 KB after; the budget keeps it there, as about 3 s on a
// 90 KB/s link. Monaco (896 KB) is the largest chunk and loads only with the
// editor; the per-chunk budget stops any lazy route from growing past it.
export const BUDGET = {
  firstLoadGzipKB: 255,
  chunkGzipKB: 900,
}

const args = process.argv.slice(2)
const dist = path.resolve(args.find((arg) => !arg.startsWith('--')) ?? 'dist')
const asJson = args.includes('--json')
const check = args.includes('--check')

const assetsDir = path.join(dist, 'assets')
const kb = (bytes) => Math.round((bytes / 1024) * 10) / 10

const files = readdirSync(assetsDir)
  .filter((name) => /\.(js|css|wasm)$/.test(name))
  .map((name) => {
    const body = readFileSync(path.join(assetsDir, name))
    return {
      name,
      kind: path.extname(name).slice(1),
      raw: statSync(path.join(assetsDir, name)).size,
      gzip: gzipSync(body).length,
    }
  })

const html = readFileSync(path.join(dist, 'index.html'), 'utf8')
const referenced = [...html.matchAll(/(?:src|href)="(?:\.\/)?assets\/([^"]+\.(?:js|css))"/g)].map(
  (match) => match[1],
)
const firstLoad = files.filter((file) => referenced.includes(file.name))

const sum = (list, key) => list.reduce((total, file) => total + file[key], 0)
const scripts = files.filter((file) => file.kind === 'js')
const report = {
  scripts: {
    files: scripts.length,
    rawKB: kb(sum(scripts, 'raw')),
    gzipKB: kb(sum(scripts, 'gzip')),
  },
  wasm: {
    files: files.filter((file) => file.kind === 'wasm').length,
    rawKB: kb(
      sum(
        files.filter((file) => file.kind === 'wasm'),
        'raw',
      ),
    ),
  },
  firstLoad: {
    files: firstLoad.map((file) => file.name),
    rawKB: kb(sum(firstLoad, 'raw')),
    gzipKB: kb(sum(firstLoad, 'gzip')),
  },
  largest: [...scripts]
    .sort((a, b) => b.gzip - a.gzip)
    .slice(0, 12)
    .map((file) => ({ name: file.name, rawKB: kb(file.raw), gzipKB: kb(file.gzip) })),
  budget: BUDGET,
}

const failures = []
if (report.firstLoad.gzipKB > BUDGET.firstLoadGzipKB) {
  failures.push(`first load ${report.firstLoad.gzipKB} KB gzipped > ${BUDGET.firstLoadGzipKB} KB`)
}
for (const file of scripts) {
  if (kb(file.gzip) > BUDGET.chunkGzipKB)
    failures.push(`${file.name} ${kb(file.gzip)} KB gzipped > ${BUDGET.chunkGzipKB} KB`)
}

if (asJson) {
  console.log(JSON.stringify({ ...report, failures }, null, 2))
} else {
  console.log(
    `Scripts: ${report.scripts.files} files, ${report.scripts.rawKB} KB (${report.scripts.gzipKB} KB gzipped)`,
  )
  if (report.wasm.files)
    console.log(`WebAssembly: ${report.wasm.files} files, ${report.wasm.rawKB} KB`)
  console.log(
    `First load: ${report.firstLoad.rawKB} KB (${report.firstLoad.gzipKB} KB gzipped) in ${report.firstLoad.files.length} files`,
  )
  console.log('Largest scripts (gzipped):')
  for (const file of report.largest)
    console.log(
      `  ${String(file.gzipKB).padStart(8)} KB  ${String(file.rawKB).padStart(9)} KB raw  ${file.name}`,
    )
  console.log(
    `Budget: first load <= ${BUDGET.firstLoadGzipKB} KB, any chunk <= ${BUDGET.chunkGzipKB} KB (gzipped)`,
  )
  for (const failure of failures) console.log(`OVER BUDGET: ${failure}`)
}
if (check && failures.length) process.exit(1)
