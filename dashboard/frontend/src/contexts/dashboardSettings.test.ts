import { describe, expect, it } from 'vitest'
import { decodeDashboardSettings } from './dashboardSettings'

const readySettings = {
  readonlyMode: false,
  serverReadonly: false,
  runtimeConfigWritable: true,
  recipeStoreWritable: true,
  setupMode: false,
  platform: 'rocm',
  envoyUrl: 'http://envoy',
  routerEvalEndpoint: 'http://router/api/v1/routing/preview',
  hostMemoryBytes: 8_268_021_760,
  gateway: 'envoy',
}

describe('decodeDashboardSettings', () => {
  it('accepts the exact current settings contract', () => {
    expect(decodeDashboardSettings(readySettings)).toEqual(readySettings)
  })

  it('reads a standalone gateway, and Envoy from a response without the field', () => {
    expect(decodeDashboardSettings({ ...readySettings, gateway: 'standalone' }).gateway).toBe(
      'standalone',
    )
    const legacy: Partial<typeof readySettings> = { ...readySettings }
    delete legacy.gateway
    expect(decodeDashboardSettings(legacy).gateway).toBe('envoy')
    expect(decodeDashboardSettings({ ...readySettings, gateway: 'other' }).gateway).toBe('envoy')
  })

  it('keeps explicit capabilities when an older response omits memory metadata', () => {
    const legacySettings: Partial<typeof readySettings> = { ...readySettings }
    delete legacySettings.hostMemoryBytes

    expect(decodeDashboardSettings(legacySettings)).toEqual({
      ...readySettings,
      hostMemoryBytes: 0,
    })
  })

  it.each([
    ['legacy readonly-only response', { readonlyMode: false }],
    ['missing split capability', { ...readySettings, runtimeConfigWritable: undefined }],
    ['missing setup mode', { ...readySettings, setupMode: undefined }],
    ['wrong platform type', { ...readySettings, platform: null }],
    ['negative host memory', { ...readySettings, hostMemoryBytes: -1 }],
    ['null host memory', { ...readySettings, hostMemoryBytes: null }],
    ['string host memory', { ...readySettings, hostMemoryBytes: '8268021760' }],
    ['non-finite host memory', { ...readySettings, hostMemoryBytes: Infinity }],
    ['array payload', []],
  ])('rejects %s instead of inferring authority', (_label, payload) => {
    expect(() => decodeDashboardSettings(payload)).toThrow()
  })
})
