import { withBasePath } from '../utils/basePath'

/** What `/api/auth/oidc/config` says about single sign-on. */
export interface SsoInfo {
  enabled: boolean
  label?: string
  logoUrl?: string
  passwordLogin: boolean
}

export const NO_SSO: SsoInfo = { enabled: false, passwordLogin: true }

/** Which ways to sign in the page offers. */
export function signInOptions(sso: SsoInfo, signupOpen: boolean) {
  const password = sso.passwordLogin || !sso.enabled
  return { sso: sso.enabled, password, signup: password && signupOpen }
}

/**
 * Whether the sign-in page goes straight to single sign-on: only when it is the
 * one way in, and not after a refused sign-in or a sign-out, so neither loops.
 */
export function shouldStartSso(
  sso: SsoInfo | null,
  opts: { refused: boolean; signedOut: boolean },
) {
  return Boolean(sso?.enabled && !sso.passwordLogin && !opts.refused && !opts.signedOut)
}

/** The start of a single sign-on, returning to `next` (a dashboard path) afterwards. */
export function ssoStartUrl(next: string | null): string {
  const start = withBasePath('/api/auth/oidc/start')
  return next && next !== '/' ? `${start}?next=${encodeURIComponent(next)}` : start
}

/** A plain sentence for the `sso_error` the sign-in callback sends back. */
export function ssoErrorMessage(code: string | null): string {
  switch (code) {
    case null:
    case '':
      return ''
    case 'denied':
      return 'The sign-in was cancelled. Try again.'
    case 'state':
      return 'The sign-in expired. Try again.'
    case 'email':
      return 'Your account has no verified email address.'
    case 'domain':
      return 'Accounts from your email domain can’t sign in here.'
    case 'role':
      return 'Your account isn’t allowed to use this dashboard. Ask an administrator.'
    case 'disabled':
      return 'This account is turned off. Ask an administrator.'
    case 'unavailable':
      return 'The sign-in service isn’t answering. Try again in a few minutes.'
    default:
      return 'Couldn’t sign you in. Try again.'
  }
}
