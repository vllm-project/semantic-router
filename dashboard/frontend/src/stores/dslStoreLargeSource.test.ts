import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { dslCompiler } from '@/lib/dslCompiler'
import { LARGE_DSL_SOURCE_CHARS } from '@/lib/dslSourceLimits'
import { useDSLStore } from './dslStore'
import { initialDSLState } from './dslStoreSupport'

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
  },
}))

describe('a large configuration in the editor', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.resetAllMocks()
    useDSLStore.setState({ ...initialDSLState, compilerReady: true })
    vi.mocked(dslCompiler.validate).mockResolvedValue({ diagnostics: [], errorCount: 0 })
    vi.mocked(dslCompiler.parseAST).mockResolvedValue({ diagnostics: [], errorCount: 0 })
  })

  afterEach(() => {
    useDSLStore.getState().reset()
    vi.useRealTimers()
  })

  it('opens the active config from the server, with its parse, and uploads nothing', async () => {
    vi.mocked(dslCompiler.active).mockResolvedValue({
      dsl: 'ROUTE a {}',
      ast: { recipes: [] } as never,
      diagnostics: [{ level: 'warning', message: 'w', line: 1, column: 1 }],
      errorCount: 0,
      source: { hash: 'active', bytes: 2_000_000 },
      readonly: true,
    })
    await useDSLStore.getState().loadFromRouter()
    expect(useDSLStore.getState()).toMatchObject({
      dslSource: 'ROUTE a {}',
      savedSource: 'ROUTE a {}',
      activeConfigHash: 'active',
      baseConfigFromRouter: true,
      ast: { recipes: [] },
    })
    expect(useDSLStore.getState().diagnostics).toHaveLength(1)
    for (const upload of [dslCompiler.decompile, dslCompiler.parseAST, dslCompiler.validate, dslCompiler.compile]) {
      expect(upload).not.toHaveBeenCalled()
    }
  })

  it('checks a large draft on demand instead of on every pause in typing', async () => {
    useDSLStore.getState().setDslSource('x'.repeat(LARGE_DSL_SOURCE_CHARS + 1))
    await vi.advanceTimersByTimeAsync(1000)
    expect(dslCompiler.parseAST).not.toHaveBeenCalled()
    expect(dslCompiler.validate).not.toHaveBeenCalled()

    useDSLStore.getState().setDslSource('ROUTE small {}')
    await vi.advanceTimersByTimeAsync(1000)
    expect(dslCompiler.parseAST).toHaveBeenCalledTimes(1)
  })
})
