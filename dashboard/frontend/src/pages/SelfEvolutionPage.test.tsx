import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import SelfEvolutionPage, { summarizeLedgerPayload } from './SelfEvolutionPage'
import { findNavItem } from '../shell/navigation'

vi.mock('../contexts/AuthContext', () => ({
  useAuthUser: () => ({ role: 'admin', permissions: ['config.read', 'config.write', 'config.deploy'] }),
}))

vi.mock('../contexts/ReadonlyContext', () => ({
  useReadonly: () => ({ isReadonly: false }),
}))

describe('SelfEvolutionPage', () => {
  it('registers the Self-Evolution route in sidebar navigation', () => {
    const match = findNavItem('/routing/self-evolution')
    expect(match?.item.id).toBe('self-evolution')
    expect(match?.group.id).toBe('routing')
  })

  it('renders cleanly on initial SSR/loading pass', () => {
    const html = renderToStaticMarkup(<SelfEvolutionPage />)
    expect(html.length).toBeGreaterThan(0)
  })

  it('summarizes ledger metrics clearly', () => {
    const summary = summarizeLedgerPayload({
      status: 'promoted',
      version: 'v2',
      metrics: { quality: 0.815, cost: 0.0024, p95_ms: 480 },
    })
    expect(summary).toContain('status=promoted')
    expect(summary).toContain('version=v2')
    expect(summary).toContain('quality=81.5%')
    expect(summary).toContain('cost=$2.400/1k')
    expect(summary).toContain('p95=480ms')
  })
})
