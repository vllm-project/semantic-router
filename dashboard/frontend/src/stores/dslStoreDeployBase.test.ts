import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { dslCompiler } from '@/lib/dslCompiler'
import { useDSLStore } from './dslStore'
import { initialDSLState } from './dslStoreSupport'

vi.mock('@/lib/dslCompiler', () => ({
  dslCompiler: {
    init: vi.fn(),
    decompile: vi.fn(),
    compile: vi.fn(),
    validate: vi.fn(),
    parseAST: vi.fn(),
    active: vi.fn(),
    activeCompiled: vi.fn(),
    activeYaml: vi.fn(),
  },
}))

const loadedConfig = 'version: v0.5\nrecipes:\n  - name: default\n'
// The server names a revision by its YAML's SHA-256.
const activeSource = {
  hash: '0329e5ec17f85c2b192cb417a90af5027563b5bc2e576cc861b223a9e1b16ebe',
  bytes: 40,
}

function stubRouter() {
  const fetchMock = vi.fn(async (url: string) => {
    if (url === '/api/router/config/yaml') return new Response(loadedConfig)
    if (url === '/api/router/config/deploy') {
      return new Response(JSON.stringify({ status: 'persisted', version: 'v2' }))
    }
    return new Response(JSON.stringify({ current: '', preview: 'rendered over the live config' }))
  })
  vi.stubGlobal('fetch', fetchMock)
  return (url: string) => {
    const call = fetchMock.mock.calls.find(([called]) => called === url) as unknown as
      | [string, RequestInit]
      | undefined
    return JSON.parse(String(call?.[1].body)) as { baseYaml: string; mode: string }
  }
}

async function previewAndDeploy() {
  useDSLStore.setState({ yamlOutput: 'recipes: []\n', dirty: false })
  await useDSLStore.getState().requestDeploy()
  await vi.waitFor(() => expect(useDSLStore.getState().deployPreviewLoading).toBe(false))
  await useDSLStore.getState().executeDeploy()
}

describe('Builder deploy base', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    useDSLStore.setState({ ...initialDSLState, compilerReady: true })
    vi.mocked(dslCompiler.decompile).mockResolvedValue({ dsl: 'ROUTE default {}' })
    vi.mocked(dslCompiler.active).mockResolvedValue({
      dsl: 'ROUTE default {}',
      diagnostics: [],
      errorCount: 0,
      source: activeSource,
      readonly: false,
    })
    vi.mocked(dslCompiler.validate).mockResolvedValue({ diagnostics: [], errorCount: 0 })
    vi.mocked(dslCompiler.parseAST).mockResolvedValue({ diagnostics: [], errorCount: 0 })
  })

  afterEach(() => {
    useDSLStore.getState().reset()
    vi.unstubAllGlobals()
  })

  // A copy loaded from the Router goes stale when another page saves, so the
  // deploy applies the draft to the config the Router has at deploy time.
  it('applies a Router-loaded draft to the live config', async () => {
    const body = stubRouter()
    await useDSLStore.getState().loadFromRouter()
    await previewAndDeploy()

    expect(body('/api/router/config/deploy/preview')).toMatchObject({
      baseYaml: '',
      mode: 'replace',
    })
    expect(body('/api/router/config/deploy')).toMatchObject({ baseYaml: '', mode: 'replace' })
  })

  it('shows an unchanged Router-loaded draft as the live config, uploading nothing', async () => {
    stubRouter()
    vi.mocked(dslCompiler.activeCompiled).mockResolvedValue({
      yaml: 'recipes: []\n',
      diagnostics: [],
      source: activeSource,
    })
    vi.mocked(dslCompiler.activeYaml).mockResolvedValue(loadedConfig)
    await useDSLStore.getState().loadFromRouter()
    await useDSLStore.getState().compile()

    await vi.waitFor(() => expect(useDSLStore.getState().renderedYamlOutput).toBe(loadedConfig))
    expect(useDSLStore.getState().yamlOutput).toBe('recipes: []\n')
    expect(dslCompiler.compile).not.toHaveBeenCalled()
    expect(fetch).not.toHaveBeenCalled()
  })

  it('renders the YAML preview of an edited Router-loaded draft over the live config', async () => {
    const body = stubRouter()
    vi.mocked(dslCompiler.compile).mockResolvedValue({ yaml: 'recipes: []\n', diagnostics: [] })
    await useDSLStore.getState().loadFromRouter()
    useDSLStore.getState().setDslSource('ROUTE edited {}')
    await useDSLStore.getState().compile()

    await vi.waitFor(() =>
      expect(useDSLStore.getState().renderedYamlOutput).toBe('rendered over the live config'),
    )
    expect(body('/api/router/config/deploy/preview')).toMatchObject({
      baseYaml: '',
      mode: 'replace',
    })
  })

  it('requires a new review when a pending import replaces the previewed draft', async () => {
    const body = stubRouter()
    useDSLStore.setState({ dslSource: 'ROUTE a {}', yamlOutput: 'draft A' })
    let finishImport!: (value: { dsl: string }) => void
    vi.mocked(dslCompiler.decompile).mockReturnValueOnce(
      new Promise((resolve) => {
        finishImport = resolve
      }),
    )
    const importing = useDSLStore.getState().importYaml('imported base B')
    await useDSLStore.getState().requestDeploy()
    await vi.waitFor(() => expect(useDSLStore.getState().deployPreviewLoading).toBe(false))
    expect(useDSLStore.getState().showDeployConfirm).toBe(true)

    finishImport({ dsl: 'ROUTE b {}' })
    await importing
    vi.mocked(dslCompiler.compile).mockResolvedValue({ yaml: 'draft B', diagnostics: [] })
    await useDSLStore.getState().compile()
    await useDSLStore.getState().executeDeploy()
    expect(fetch).not.toHaveBeenCalledWith('/api/router/config/deploy', expect.anything())
    expect(useDSLStore.getState().showDeployConfirm).toBe(false)

    await useDSLStore.getState().requestDeploy()
    await vi.waitFor(() => expect(useDSLStore.getState().deployPreviewLoading).toBe(false))
    await useDSLStore.getState().executeDeploy()
    expect(body('/api/router/config/deploy')).toMatchObject({
      yaml: 'draft B',
      dsl: 'ROUTE b {}',
      baseYaml: 'imported base B',
    })
  })

  it('keeps the unknown fields of a newer Router config until another draft replaces it', async () => {
    const unknown = ['unknown field "providers.defaults.newer_default_policy"']
    vi.mocked(dslCompiler.active).mockResolvedValue({
      dsl: 'ROUTE default {}',
      diagnostics: [],
      errorCount: 0,
      source: activeSource,
      readonly: true,
      unknown_fields: unknown,
    })
    stubRouter()
    await useDSLStore.getState().loadFromRouter()
    expect(useDSLStore.getState().activeUnknownFields).toEqual(unknown)

    await useDSLStore.getState().importYaml('version: v0.5\nlisteners: []\n')
    expect(useDSLStore.getState().activeUnknownFields).toEqual([])
  })

  it('still deploys an imported config as the new base', async () => {
    const body = stubRouter()
    await useDSLStore.getState().loadFromRouter()
    await useDSLStore.getState().importYaml('version: v0.5\nlisteners: []\n')
    await previewAndDeploy()

    expect(body('/api/router/config/deploy')).toMatchObject({
      baseYaml: 'version: v0.5\nlisteners: []\n',
      mode: 'replace',
    })
  })
})
