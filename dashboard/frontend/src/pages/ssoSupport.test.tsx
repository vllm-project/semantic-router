import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it, vi } from 'vitest'

import SsoSignIn from './SsoSignIn'
import { NO_SSO, shouldStartSso, signInOptions, ssoErrorMessage, ssoStartUrl } from './ssoSupport'

const servedUnder = (base: string) => {
  vi.stubGlobal('window', { location: { origin: 'https://dashboard.example.com' } })
  vi.stubGlobal('document', { querySelector: () => ({ getAttribute: () => `${base}/` }) })
}

afterEach(() => vi.unstubAllGlobals())

describe('single sign-on on the sign-in page', () => {
  it('offers only single sign-on when password sign-in is off', () => {
    const sso = { enabled: true, label: 'Example', passwordLogin: false }
    expect(signInOptions(sso, true)).toEqual({ sso: true, password: false, signup: false })
    expect(signInOptions({ ...sso, passwordLogin: true }, true)).toEqual({
      sso: true,
      password: true,
      signup: true,
    })
    expect(signInOptions(NO_SSO, false)).toEqual({ sso: false, password: true, signup: false })
    // Without single sign-on the password form always shows, so nobody is locked out.
    expect(signInOptions({ enabled: false, passwordLogin: false }, false).password).toBe(true)
  })

  it('starts under the base path and returns to the page the person asked for', () => {
    servedUnder('/vllm-sr')
    expect(ssoStartUrl('/routing/topology?scope=a')).toBe(
      '/vllm-sr/api/auth/oidc/start?next=%2Frouting%2Ftopology%3Fscope%3Da',
    )
    expect(ssoStartUrl(null)).toBe('/vllm-sr/api/auth/oidc/start')
    expect(ssoStartUrl('/')).toBe('/vllm-sr/api/auth/oidc/start')
  })

  it('says in plain words why a sign-in was refused', () => {
    expect(ssoErrorMessage(null)).toBe('')
    expect(ssoErrorMessage('domain')).toMatch(/email domain/)
    expect(ssoErrorMessage('role')).toMatch(/Ask an administrator/)
    expect(ssoErrorMessage('<script>')).toBe('Couldn’t sign you in. Try again.')
    for (const code of [
      'denied',
      'state',
      'email',
      'domain',
      'role',
      'disabled',
      'unavailable',
      'token',
    ]) {
      expect(ssoErrorMessage(code)).not.toMatch(/oidc|token|nonce|state|HTTP|40\d/i)
    }
  })

  it('renders one Sign in with <label> link to the start', () => {
    const html = renderToStaticMarkup(
      <SsoSignIn
        info={{ enabled: true, label: 'Example', passwordLogin: false }}
        next={null}
        primary
      />,
    )
    expect(html).toContain('Sign in with Example')
    expect(html).toContain('href="/api/auth/oidc/start"')
    expect(html.match(/<a /g)).toHaveLength(1)
  })
})

describe('going straight to single sign-on', () => {
  const ssoOnly = { enabled: true, label: 'Example', passwordLogin: false }
  it('goes when it is the only way in', () => {
    expect(shouldStartSso(ssoOnly, { refused: false, signedOut: false })).toBe(true)
  })
  it('stays on the page after a refusal, a sign-out, or when passwords also work', () => {
    expect(shouldStartSso(ssoOnly, { refused: true, signedOut: false })).toBe(false)
    expect(shouldStartSso(ssoOnly, { refused: false, signedOut: true })).toBe(false)
    expect(
      shouldStartSso({ ...ssoOnly, passwordLogin: true }, { refused: false, signedOut: false }),
    ).toBe(false)
    expect(shouldStartSso(null, { refused: false, signedOut: false })).toBe(false)
  })
})
