import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

describe('Dashboard authenticated caches', () => {
  it('clears the authenticated cache boundary when the session snapshot can change', () => {
    const source = readFileSync(new URL('./AuthContext.tsx', import.meta.url), 'utf8')

    expect(source).toContain('clearAuthenticatedCaches()')
    expect(source).toContain('const nextAccessSnapshot = authUserAccessSnapshot(result.user)')
    expect(source).toContain('nextAccessSnapshot !== userAccessSnapshot.current')
    expect(source).toContain('accessKey,')
  })

  it('remounts the authenticated route subtree when identity or access changes', () => {
    const source = readFileSync(new URL('../app/AppRouter.tsx', import.meta.url), 'utf8')

    expect(source).toContain('const { user, refreshSession, accessKey } = useAuth()')
    expect(source).toContain('<AuthenticatedShell key={accessKey} />')
  })
})
