import { describe, expect, it } from 'vitest'

import {
  createLatestUsersRequest,
  createPasswordResetKeys,
  describeUserUpdateFailure,
  isUsersRequestAbortError,
  MAX_PASSWORD_BYTES,
  passwordByteLength,
  validateUserPassword,
} from './usersPageSupport'

describe('users page request support', () => {
  it('aborts and marks an older user-list request stale', () => {
    const requests = createLatestUsersRequest()
    const first = requests.start()
    const second = requests.start()

    expect(first.signal.aborted).toBe(true)
    expect(first.isCurrent()).toBe(false)
    expect(second.signal.aborted).toBe(false)
    expect(second.isCurrent()).toBe(true)

    requests.abort()
    expect(second.signal.aborted).toBe(true)
    expect(second.isCurrent()).toBe(false)
  })

  it('recognizes fetch abort errors without hiding real failures', () => {
    expect(isUsersRequestAbortError(new DOMException('stale', 'AbortError'))).toBe(true)
    expect(isUsersRequestAbortError(new Error('network failed'))).toBe(false)
  })
})

describe('user password validation', () => {
  it('measures passwords in bytes rather than characters', () => {
    expect(passwordByteLength('a'.repeat(72))).toBe(72)
    // 25 CJK characters are 75 bytes, so a character count would wrongly pass.
    expect('好'.repeat(25)).toHaveLength(25)
    expect(passwordByteLength('好'.repeat(25))).toBe(75)
  })

  it('accepts a password at the bcrypt limit and rejects one past it', () => {
    expect(validateUserPassword('a'.repeat(MAX_PASSWORD_BYTES), 'edit')).toBeNull()
    expect(validateUserPassword('a'.repeat(MAX_PASSWORD_BYTES + 1), 'edit')).toContain(
      'at most 72 bytes',
    )
  })

  it('rejects a multibyte password that is short in characters but too long in bytes', () => {
    const password = '好'.repeat(25)

    expect(password.length).toBeLessThan(MAX_PASSWORD_BYTES)
    expect(validateUserPassword(password, 'edit')).toContain('at most 72 bytes')
  })

  it('treats a blank password as keep-current when editing and as missing when creating', () => {
    expect(validateUserPassword('', 'edit')).toBeNull()
    expect(validateUserPassword('', 'create')).toContain('required')
  })
})

describe('user update failure reporting', () => {
  it('reports a failure before the role write as a plain failure', () => {
    expect(describeUserUpdateFailure(new Error('Forbidden'), false)).toBe('Forbidden')
  })

  it('says what was saved when the role write committed and a later step failed', () => {
    const message = describeUserUpdateFailure(new Error('Unauthorized'), true)

    expect(message).toContain('Role and status were saved')
    expect(message).toContain('Unauthorized')
  })

  it('does not claim the password is unchanged when the reset outcome is unknown', () => {
    const message = describeUserUpdateFailure(new TypeError('Failed to fetch'), true, true)

    expect(message).toContain('may or may not have changed')
    expect(message).toContain('Failed to fetch')
    expect(message).not.toContain('was not changed')
  })

  it('describes non-Error rejections without losing the reason', () => {
    expect(describeUserUpdateFailure('connection reset', true)).toContain('connection reset')
  })
})

describe('password reset idempotency keys', () => {
  it('reuses the key when the same reset is retried', () => {
    let next = 0
    const keys = createPasswordResetKeys(() => `key-${++next}`)

    expect(keys.keyFor('user-1', 'first-password')).toBe('key-1')
    expect(keys.keyFor('user-1', 'first-password')).toBe('key-1')
  })

  it('uses a new key for an edited password, another user or after rotation', () => {
    let next = 0
    const keys = createPasswordResetKeys(() => `key-${++next}`)

    expect(keys.keyFor('user-1', 'first-password')).toBe('key-1')
    expect(keys.keyFor('user-1', 'second-password')).toBe('key-2')
    expect(keys.keyFor('user-2', 'second-password')).toBe('key-3')
    keys.rotate()
    expect(keys.keyFor('user-2', 'second-password')).toBe('key-4')
  })

  it('generates distinct keys by default', () => {
    const first = createPasswordResetKeys().keyFor('user-1', 'password')
    const second = createPasswordResetKeys().keyFor('user-1', 'password')

    expect(first).toMatch(/^dashboard-password-reset-[0-9a-f]{32}$/)
    expect(second).not.toBe(first)
  })
})
