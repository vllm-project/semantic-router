import { describe, expect, it } from 'vitest'

import { emailDomainAllowed, signupPasswordRules } from './signupSupport'

const info = { minPasswordLength: 10, maxPasswordBytes: 72 }

describe('signup password rules', () => {
  it('checks length, the email and repetition', () => {
    const met = (email: string, password: string) =>
      Object.fromEntries(
        signupPasswordRules(email, password, info).map((rule) => [rule.id, rule.met]),
      )
    expect(met('ada@example.test', 'a-long-passphrase')).toEqual({
      length: true,
      email: true,
      repeat: true,
    })
    expect(met('ada@example.test', 'short')).toMatchObject({ length: false })
    expect(met('rosalind@example.test', 'rosalind-2026')).toMatchObject({ email: false })
    expect(met('ada@example.test', 'zzzzzzzzzzzz')).toMatchObject({ repeat: false })
    expect(met('ada@example.test', 'é'.repeat(40))).toMatchObject({ length: false })
  })

  it('allows a listed domain and its subdomains', () => {
    expect(emailDomainAllowed('a@example.test', null)).toBe(true)
    expect(emailDomainAllowed('a@team.example.test', ['example.test'])).toBe(true)
    expect(emailDomainAllowed('a@example.testing', ['example.test'])).toBe(false)
  })
})
