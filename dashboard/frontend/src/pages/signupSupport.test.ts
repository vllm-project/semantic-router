import { describe, expect, it } from 'vitest'

import { emailDomainAllowed, passwordProblem, signupErrorMessage } from './signupSupport'

const info = { minPasswordLength: 10, maxPasswordBytes: 72 }

describe('sign-up password', () => {
  it('names only the first rule a password breaks, in a few words', () => {
    expect(passwordProblem('ada@example.test', 'a-long-passphrase', info)).toBeNull()
    expect(passwordProblem('ada@example.test', 'short', info)).toBe('Use at least 10 characters.')
    expect(passwordProblem('rosalind@example.test', 'rosalind-2026', info)).toBe(
      'Don’t use your email in the password.',
    )
    expect(passwordProblem('ada@example.test', 'zzzzzzzzzzzz', info)).toBe(
      'Choose a stronger password.',
    )
    expect(passwordProblem('ada@example.test', 'é'.repeat(40), info)).toBe(
      'Use a shorter password.',
    )
  })

  it('allows a listed domain and its subdomains', () => {
    expect(emailDomainAllowed('a@example.test', null)).toBe(true)
    expect(emailDomainAllowed('a@team.example.test', ['example.test'])).toBe(true)
    expect(emailDomainAllowed('a@example.testing', ['example.test'])).toBe(false)
  })

  it('turns server refusals into short messages without codes', () => {
    expect(signupErrorMessage('email_taken')).toBe('That email already has an account.')
    for (const code of ['signup_limited', 'signup_closed', 'invalid_proof', 'weak_password', '']) {
      expect(signupErrorMessage(code)).not.toMatch(/_|403|proof|token|cookie|role/i)
    }
  })
})
