import { spawnSync } from 'node:child_process'
import { cpSync, mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'

const root = fileURLToPath(new URL('../../../../', import.meta.url))
const generator = 'dashboard/frontend/scripts/generate-decision-runtime-catalog.py'
const backendProjection = 'src/semantic-router/pkg/config/decision_catalog.generated.json'
const releaseProjection = 'src/model-runtime/vllm_srun/registry/releases.generated.json'
const projection = 'dashboard/frontend/src/pages/decisionRuntimeCatalog.generated.json'
const editorial = 'tools/docs/supported_models.yaml'
const runtime = 'src/model-runtime/vllm_srun/'
const sources = [
  'registry/tables/common.py',
  'registry/tables/decision1.py',
  'registry/tables/decision2.py',
  'registry/tables/decision3.py',
  'registry/tables/vela2.py',
  'registry/tables/vela3.py',
  'registry/tables/vela3_d3.py',
  'registry/tables/vela3_pico.py',
  'registry/tables/vela1.py',
  'registry/tables/omni.py',
  'registry/tables/mobius.py',
  'families/vela2/request.py',
  'families/vela2/family.py',
  'families/vela2/package.py',
  'families/vela3_shared.py',
  'systemone.py',
  'families/decision1/questions.py',
  'families/decision1/family.py',
  'families/decision2/family.py',
  'families/decision3/family.py',
  'families/vela3/family.py',
  'families/vela3/vision_model.py',
  'families/vela3_d3/family.py',
  'families/vela3_pico/family.py',
  'families/mobius/family.py',
].map((path) => runtime + path)

function copyFixture() {
  const fixture = mkdtempSync(join(tmpdir(), 'decision-catalog-projection-'))
  for (const file of [
    generator,
    projection,
    backendProjection,
    releaseProjection,
    editorial,
    ...sources,
  ]) {
    mkdirSync(dirname(join(fixture, file)), { recursive: true })
    cpSync(join(root, file), join(fixture, file))
  }
  writeFileSync(
    join(fixture, runtime, '__init__.py'),
    'raise AssertionError("runtime import forbidden")\n',
  )
  return fixture
}

// Loads the generator as a module and reads one editorial file with it, as the projection does.
function readEditorial(yaml) {
  const directory = mkdtempSync(join(tmpdir(), 'decision-catalog-editorial-'))
  try {
    const file = join(directory, 'supported_models.yaml')
    writeFileSync(file, yaml)
    const script = [
      'import importlib.util, json, pathlib, sys',
      'spec = importlib.util.spec_from_file_location("generator", sys.argv[1])',
      'module = importlib.util.module_from_spec(spec)',
      'spec.loader.exec_module(module)',
      'module.EDITORIAL = pathlib.Path(sys.argv[2])',
      'print(json.dumps(module.editorial()))',
    ].join('\n')
    const run = spawnSync('python3', ['-c', script, join(root, generator), file], {
      encoding: 'utf8',
    })
    return {
      status: run.status,
      stderr: run.stderr,
      value: run.status === 0 ? JSON.parse(run.stdout) : null,
    }
  } finally {
    rmSync(directory, { recursive: true, force: true })
  }
}

describe('Decision catalog generation boundary', () => {
  // Twelve python3 runs of the generator take longer than vitest's 5 s default on CI runners.
  it('checks drift in sources and output without importing the ML runtime or rewriting files', () => {
    const fixture = copyFixture()
    try {
      const check = () =>
        spawnSync('python3', [join(fixture, generator), '--check'], { encoding: 'utf8' })
      expect(check().status).toBe(0)
      const originalProjection = readFileSync(join(fixture, projection), 'utf8')
      for (const [file, from, to] of [
        [projection, '597103104-never-present', 'unused'],
        [releaseProjection, 'c1e64d4f872cb38bc58502e6888340100bab9d55', 'b'.repeat(40)],
        [
          runtime + 'registry/tables/omni.py',
          '2ff2d66385dbdd661a560ec3e8bcb45a0527d92e',
          'c'.repeat(40),
        ],
        [
          runtime + 'registry/tables/decision2.py',
          'cd49ea3813fd8ba0928a9a23ef6c9a0f2f0cd764',
          'a'.repeat(40),
        ],
        [runtime + 'registry/tables/vela3_d3.py', '4_792_108_035', '4_792_108_036'],
        [runtime + 'registry/tables/common.py', '"vllm-sr"', '"new-provider"'],
        [
          runtime + 'systemone.py',
          '("choice", "noul", "score")',
          '("choice", "noul", "score", "span")',
        ],
        [
          runtime + 'families/vela3_shared.py',
          'SPAN_HEADS = ("router",)',
          'SPAN_HEADS = ("broad",)',
        ],
        [
          runtime + 'families/vela3/vision_model.py',
          'MODALITIES = ("text", "image")',
          'MODALITIES = ("text", "image", "video")',
        ],
        // A vela3 backbone the projection does not know fails instead of being left out.
        [runtime + 'registry/tables/vela3.py', '"ultravbert"', '"ultravbert2"'],
        [editorial, 'The default decision model.', 'The decision model.'],
      ]) {
        const path = join(fixture, file)
        const before = readFileSync(path, 'utf8')
        writeFileSync(path, file === projection ? '{"models":[]}' : before.replace(from, to))
        expect(check().status, file).not.toBe(0)
        if (file !== projection)
          expect(readFileSync(join(fixture, projection), 'utf8')).toBe(originalProjection)
        writeFileSync(path, before)
      }
      rmSync(join(fixture, projection))
      expect(check().status).not.toBe(0)
      expect(spawnSync('python3', [join(fixture, generator)], { encoding: 'utf8' }).status).toBe(0)
      expect(check().status).toBe(0)
    } finally {
      rmSync(fixture, { recursive: true, force: true })
    }
  }, 60_000)

  it('lists every release of a served family with its registry facts and editorial family', () => {
    const fixture = copyFixture()
    try {
      expect(spawnSync('python3', [join(fixture, generator)], { encoding: 'utf8' }).status).toBe(0)
      const models = JSON.parse(readFileSync(join(fixture, projection), 'utf8')).models
      const model = (id) => models.find((entry) => entry.id === id)
      expect(models.filter((entry) => 'pending' in entry)).toEqual([])
      expect(model('vllm-sr/vela3.1-fast')).toMatchObject({
        family: 'vela3',
        familyLabel: 'Vela 3.1',
        parameters: 1_927_527_449,
        minMemoryGiB: 15,
      })
      for (const [id, parameters, minMemoryGiB] of [
        ['vllm-sr/vela3.1-pico-150m', 153_207_299, 2],
        ['vllm-sr/vela3.1-pico-380m', 380_961_027, 3],
      ])
        expect(model(id)).toMatchObject({
          family: 'vela3_pico',
          familyLabel: 'Vela 3.1',
          backbone: 'ultrabert',
          parameters,
          minMemoryGiB,
        })
      for (const id of ['vllm-sr/vela3.1-fast', 'vllm-sr/vela3.1-pico-150m'])
        expect(model(id).questionTypes.length).toBeGreaterThan(0)
      expect(model('vllm-sr/vela3-fast-vision')).toMatchObject({
        family: 'vela3',
        backbone: 'ultravbert',
        questionTypes: ['choice', 'noul'],
        modalities: ['text', 'image'],
        spanHeads: [],
      })
    } finally {
      rmSync(fixture, { recursive: true, force: true })
    }
  }, 30_000)

  it('reads an editorial summary in any YAML style, and refuses one it cannot read', () => {
    const read = readEditorial(`families:
  x:
    label: 'It''s X'
models:
  a/folded:
    summary: >-
      One two
      three.
  a/plain:
    summary: One two
      three.
  a/single:
    summary: 'The smallest model: two
      questions.'
  a/double:
    summary: "Say \\"hi\\"
      twice."
  a/block-list:
    page: a
    records:
    - one.md
    - two.md
    summary: After a block list.
  a/flow-list:
    records: [one.md, two.md]
    summary: After a flow list.
`)
    expect(read.status, read.stderr).toBe(0)
    const [families, models] = read.value
    expect(families.x.label).toBe("It's X")
    expect(
      Object.fromEntries(Object.entries(models).map(([id, entry]) => [id, entry.summary])),
    ).toEqual({
      'a/folded': 'One two three.',
      'a/plain': 'One two three.',
      'a/single': 'The smallest model: two questions.',
      'a/double': 'Say "hi" twice.',
      'a/block-list': 'After a block list.',
      'a/flow-list': 'After a flow list.',
    })
    // A summary the reader cannot read stops the run; it never becomes a cut-off one.
    for (const summary of [
      "'Never closed",
      '"Never closed',
      "'Closed' and more",
      '|\n      literal',
      '[a, b]',
    ]) {
      const refused = readEditorial(`models:\n  a/bad:\n    summary: ${summary}\n`)
      expect(refused.status, summary).not.toBe(0)
      expect(refused.stderr, summary).toContain('summary')
    }
  })
})
