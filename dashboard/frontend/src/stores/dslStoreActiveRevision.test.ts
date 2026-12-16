import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { dslCompiler } from '@/lib/dslCompiler'
import { LARGE_DSL_SOURCE_CHARS } from '@/lib/dslSourceLimits'
import { useDSLStore } from './dslStore'
import { initialDSLState } from './dslStoreSupport'
import { renderCanonicalYaml } from './dslStoreYamlSupport'

vi.mock('@/lib/dslCompiler', () => ({
  dslCompiler: {
    init: vi.fn(),
    compile: vi.fn(),
    validate: vi.fn(),
    parseAST: vi.fn(),
    decompile: vi.fn(),
    format: vi.fn(),
    cancelPending: vi.fn(),
    active: vi.fn(),
    activeCompiled: vi.fn(),
    activeYaml: vi.fn(),
  },
}))
vi.mock('./dslStoreYamlSupport', () => ({ renderCanonicalYaml: vi.fn() }))

const yamlA = 'version: v0.3\nroute: a\n'
const yamlB = 'version: v0.3\nroute: b\n'
// SHA-256 of each, the way the server names a revision.
const HASHES: Record<string, string> = {
  [yamlA]: 'cfa0b8651573f1782278f5acac495d1954e420c60c835f71cb3cfaa8696fd5c7',
  [yamlB]: 'fd5b5d5e0f4851752bf5fd1322b8dc1f051f92f6992209b66e93040ec8604880',
}
const sha256 = (text: string) => HASHES[text]

const settle = async () => {
  for (let i = 0; i < 5; i++) await new Promise((resolve) => setTimeout(resolve, 0))
}

describe('the active configuration changing under the editor', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    useDSLStore.setState({
      ...initialDSLState,
      compilerReady: true,
      dslSource: 'ROUTE a {}',
      savedSource: 'ROUTE a {}',
      activeConfigHash: sha256(yamlA),
      baseConfigFromRouter: true,
    })
    vi.mocked(dslCompiler.compile).mockResolvedValue({
      yaml: 'compiled-from-draft',
      diagnostics: [],
    } as never)
    vi.mocked(renderCanonicalYaml).mockResolvedValue('rendered-from-draft')
  })

  afterEach(() => useDSLStore.getState().reset())

  it('uses the server compile while the active config is the one loaded', async () => {
    vi.mocked(dslCompiler.activeCompiled).mockResolvedValue({
      yaml: 'compiled-A',
      diagnostics: [],
      source: { hash: sha256(yamlA), bytes: 1 },
    } as never)
    vi.mocked(dslCompiler.activeYaml).mockResolvedValue(yamlA)
    await useDSLStore.getState().compile()
    await settle()
    expect(dslCompiler.compile).not.toHaveBeenCalled()
    expect(useDSLStore.getState()).toMatchObject({
      yamlOutput: 'compiled-A',
      renderedYamlOutput: yamlA,
    })
  })

  it('compiles the loaded draft when the active config changed before compile', async () => {
    vi.mocked(dslCompiler.activeCompiled).mockResolvedValue({
      yaml: 'compiled-B',
      diagnostics: [],
      source: { hash: sha256(yamlB), bytes: 1 },
    } as never)
    vi.mocked(dslCompiler.activeYaml).mockResolvedValue(yamlB)
    await useDSLStore.getState().compile()
    await settle()
    expect(dslCompiler.compile).toHaveBeenCalledWith('ROUTE a {}')
    expect(dslCompiler.activeYaml).not.toHaveBeenCalled()
    expect(useDSLStore.getState()).toMatchObject({
      yamlOutput: 'compiled-from-draft',
      renderedYamlOutput: 'rendered-from-draft',
    })
  })

  it('keeps the YAML preview on the loaded revision when the config changes after compile', async () => {
    vi.mocked(dslCompiler.activeCompiled).mockResolvedValue({
      yaml: 'compiled-A',
      diagnostics: [],
      source: { hash: sha256(yamlA), bytes: 1 },
    } as never)
    vi.mocked(dslCompiler.activeYaml).mockResolvedValue(yamlB)
    await useDSLStore.getState().compile()
    await settle()
    expect(useDSLStore.getState().renderedYamlOutput).toBe('rendered-from-draft')
  })
})

describe('checking a large draft', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    useDSLStore.setState({ ...initialDSLState, compilerReady: true })
  })

  afterEach(() => useDSLStore.getState().reset())

  it('brings the outline and forms up to date', async () => {
    vi.mocked(dslCompiler.parseAST).mockResolvedValue({
      ast: { recipes: ['new'] },
      diagnostics: [],
      errorCount: 0,
    } as never)
    useDSLStore.setState({ dslSource: 'x'.repeat(LARGE_DSL_SOURCE_CHARS + 1) })
    await useDSLStore.getState().validate()
    expect(dslCompiler.parseAST).toHaveBeenCalledTimes(1)
    expect(dslCompiler.validate).not.toHaveBeenCalled()
    expect(useDSLStore.getState().ast).toEqual({ recipes: ['new'] })
  })
})
