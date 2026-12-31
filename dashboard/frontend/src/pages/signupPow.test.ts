import { describe, expect, it } from 'vitest'

import { leadingZeroBits, sha256Words, solveProof } from './signupPow'

const hex = (words: Uint32Array) =>
  [...words].map((word) => word.toString(16).padStart(8, '0')).join('')

describe('signup proof of work', () => {
  it('hashes like SHA-256', () => {
    const encode = (text: string) => new TextEncoder().encode(text)
    expect(hex(sha256Words(encode('abc')))).toBe(
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    )
    expect(hex(sha256Words(encode('')))).toBe(
      'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    )
    const long =
      'v1.1764900000.20.0123456789abcdef0123456789abcdef.0123456789abcdef0123456789abcdef:123456'
    expect(hex(sha256Words(encode(long)))).toHaveLength(64)
  })

  it('finds a nonce that meets the difficulty', () => {
    const challenge = 'v1.1764900000.10.00ff.abcd'
    const nonce = solveProof(challenge, 10)
    expect(nonce).not.toBeNull()
    expect(
      leadingZeroBits(sha256Words(new TextEncoder().encode(`${challenge}:${nonce}`))),
    ).toBeGreaterThanOrEqual(10)
    expect(solveProof(challenge, 30, 0, 50)).toBeNull()
  })
})
