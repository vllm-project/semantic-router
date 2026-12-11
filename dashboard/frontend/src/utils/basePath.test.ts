import { afterEach, describe, expect, it, vi } from 'vitest'

import { appBasePath, withBasePath } from './basePath'

function servedAt(href: string | null) {
  vi.stubGlobal('window', { location: { origin: 'https://dashboard.example.test' } })
  vi.stubGlobal('document', {
    querySelector: (selector: string) =>
      selector === 'base' && href !== null ? { getAttribute: () => href } : null,
  })
}

describe('base path', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('reads the base the backend writes into the page', () => {
    servedAt('/vllm-sr/')
    expect(appBasePath()).toBe('/vllm-sr')
    servedAt('/')
    expect(appBasePath()).toBe('')
    servedAt(null)
    expect(appBasePath()).toBe('')
  })

  it('keeps root-relative paths under the base', () => {
    servedAt('/vllm-sr/')
    expect(withBasePath('/api/router/docs')).toBe('/vllm-sr/api/router/docs')
    expect(withBasePath('/vllm-sr/api/settings')).toBe('/vllm-sr/api/settings')
    expect(withBasePath('/vllm-sr')).toBe('/vllm-sr')
    expect(withBasePath('https://example.com/x')).toBe('https://example.com/x')
    expect(withBasePath('//cdn.example.com/x')).toBe('//cdn.example.com/x')
    expect(withBasePath('relative/path')).toBe('relative/path')
  })

  it('leaves paths alone at the root', () => {
    servedAt('/')
    expect(withBasePath('/api/router/docs')).toBe('/api/router/docs')
  })
})
