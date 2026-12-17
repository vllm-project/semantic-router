import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { TooltipProvider } from '../ui'
import type { ServiceStatus, SystemStatus } from '../utils/routerRuntime'
import { SetupSuccessView } from './SetupWizardReviewPanel'
import {
  describeSetupRouterReadiness,
  SETUP_CONFIG_SUPERSEDED_DETAIL,
  SETUP_CONFIG_SYNC_DETAIL,
  type SetupRouterReadiness,
} from './setupRouterReadiness'
import type { RouterConfigWarning } from '../utils/configSaveWarnings'

const service = (
  name: string,
  status: string,
  healthy: boolean,
  message: string,
  component = 'container',
): ServiceStatus => ({ name, status, healthy, message, component })

const systemStatus = (
  services: ServiceStatus[],
  extra: Partial<SystemStatus> = {},
): SystemStatus => ({
  overall: services.every((entry) => entry.healthy) ? 'healthy' : 'degraded',
  deployment_type: 'docker',
  services,
  ...extra,
})

describe('describeSetupRouterReadiness', () => {
  it('is checking until the status answers', () => {
    expect(describeSetupRouterReadiness(null)).toEqual({ state: 'checking' })
  })

  it('is ready once routing access is healthy', () => {
    const status = systemStatus([
      service('Routing access', 'running', true, 'Ready', 'gateway'),
      service('Router', 'running', true, 'Running'),
      service('Dashboard', 'running', true, 'Running'),
    ])
    expect(describeSetupRouterReadiness(status).state).toBe('ready')
  })

  it('reports a Router that never started as stopped, with its status message', () => {
    // `vllm-sr serve` exited: no heartbeat, the activation is still pending.
    const status = systemStatus([
      service(
        'Routing access',
        'unavailable',
        false,
        'Router or gateway is unavailable',
        'gateway',
      ),
      service(
        'Router',
        'not running',
        false,
        'Not running: run `vllm-sr serve` to apply the saved configuration',
      ),
      service('Dashboard', 'running', true, 'Running'),
    ])
    expect(describeSetupRouterReadiness(status)).toEqual({
      state: 'stopped',
      detail: 'Not running: run `vllm-sr serve` to apply the saved configuration',
    })
  })

  it('is starting while serve brings the Router up, with the runtime progress', () => {
    const status = systemStatus(
      [
        service(
          'Routing access',
          'unavailable',
          false,
          'Router or gateway is unavailable',
          'gateway',
        ),
        service('Router', 'running', true, 'Running'),
        service('Dashboard', 'running', true, 'Running'),
      ],
      {
        router_runtime: {
          phase: 'downloading_models',
          ready: false,
          message: 'Downloading models',
        },
      },
    )
    expect(describeSetupRouterReadiness(status)).toEqual({
      state: 'starting',
      detail: 'Downloading models',
    })
  })

  it('is starting while the attached serve has not created the Router yet', () => {
    const status = systemStatus([
      service(
        'Routing access',
        'unavailable',
        false,
        'Router or gateway is unavailable',
        'gateway',
      ),
      service('Router', 'starting', false, 'Starting: `vllm-sr serve` is starting it'),
    ])
    expect(describeSetupRouterReadiness(status)).toEqual({
      state: 'starting',
      detail: 'Starting: `vllm-sr serve` is starting it',
    })
  })

  it('treats a stopped Envoy as not ready even when the Router answers', () => {
    const status = systemStatus([
      service(
        'Routing access',
        'unavailable',
        false,
        'Router or gateway is unavailable',
        'gateway',
      ),
      service('Router', 'running', true, 'Running'),
      service('Envoy', 'not running', false, 'Not running: run `vllm-sr serve`'),
    ])
    expect(describeSetupRouterReadiness(status).state).toBe('stopped')
  })

  it('does not treat an already-healthy Router as serving a saved live-reload config', () => {
    const status = systemStatus([
      service('Routing access', 'running', true, 'Ready', 'gateway'),
      service('Router', 'running', true, 'Running'),
      service('Dashboard', 'running', true, 'Running'),
    ])
    const saved = 'saved-document'
    expect(
      describeSetupRouterReadiness(
        status,
        { activation_status: 'pending', generated_runtime_hash: saved, active_runtime_hash: 'previous' },
        saved,
      ),
    ).toEqual({ state: 'syncing', detail: SETUP_CONFIG_SYNC_DETAIL })
  })

  it('is ready once the Router activates the exact saved document', () => {
    const status = systemStatus([
      service('Routing access', 'running', true, 'Ready', 'gateway'),
      service('Router', 'running', true, 'Running'),
    ])
    const saved = 'saved-document'
    expect(
      describeSetupRouterReadiness(
        status,
        { activation_status: 'active', generated_runtime_hash: saved, active_runtime_hash: saved },
        saved,
      ).state,
    ).toBe('ready')
  })

  it('reports a rejected saved document instead of waiting for the sync forever', () => {
    const saved = 'saved-document'
    expect(
      describeSetupRouterReadiness(
        null,
        {
          activation_status: 'failed',
          generated_runtime_hash: saved,
          activation: { status: 'rejected', error: 'bad decision' },
        },
        saved,
      ),
    ).toEqual({ state: 'stopped', detail: 'bad decision' })
  })

  it('reports this setup as superseded when a later save activates instead', () => {
    const status = systemStatus([
      service('Routing access', 'running', true, 'Ready', 'gateway'),
      service('Router', 'running', true, 'Running'),
    ])
    expect(
      describeSetupRouterReadiness(
        status,
        {
          activation_status: 'active',
          generated_runtime_hash: 'later-save',
          active_runtime_hash: 'later-save',
        },
        'this-setup',
      ),
    ).toEqual({ state: 'superseded', detail: SETUP_CONFIG_SUPERSEDED_DETAIL })
  })

  it("does not show a later save's rejection as this setup's failure", () => {
    const result = describeSetupRouterReadiness(
      null,
      {
        activation_status: 'failed',
        generated_runtime_hash: 'later-save',
        activation: { status: 'rejected', error: 'the later save was rejected' },
      },
      'this-setup',
    )
    expect(result).toEqual({ state: 'superseded', detail: SETUP_CONFIG_SUPERSEDED_DETAIL })
    expect(result.detail).not.toContain('the later save was rejected')
  })

  it('is ready when this setup is active and a later save is pending', () => {
    const status = systemStatus([
      service('Routing access', 'running', true, 'Ready', 'gateway'),
      service('Router', 'running', true, 'Running'),
    ])
    expect(
      describeSetupRouterReadiness(
        status,
        {
          activation_status: 'pending',
          generated_runtime_hash: 'later-save',
          active_runtime_hash: 'this-setup',
        },
        'this-setup',
      ),
    ).toEqual({ state: 'ready' })
  })

  it('is ready when this setup is active and a later save was rejected', () => {
    const status = systemStatus([
      service('Routing access', 'running', true, 'Ready', 'gateway'),
      service('Router', 'running', true, 'Running'),
    ])
    expect(
      describeSetupRouterReadiness(
        status,
        {
          activation_status: 'failed',
          generated_runtime_hash: 'later-save',
          active_runtime_hash: 'this-setup',
          activation: { status: 'rejected', error: 'the later save was rejected' },
        },
        'this-setup',
      ),
    ).toEqual({ state: 'ready' })
  })
})

const renderSuccess = (
  readiness: SetupRouterReadiness,
  activationMessage?: string,
  warnings?: RouterConfigWarning[],
) =>
  renderToStaticMarkup(
    createElement(
      TooltipProvider,
      null,
      createElement(SetupSuccessView, {
        baseUrl: 'http://localhost:8899/v1',
        defaultModel: 'auto',
        summary: '1 model · From scratch',
        leaving: false,
        readiness,
        activationMessage,
        warnings,
        onTest: () => undefined,
        onDashboard: () => undefined,
      }),
    ),
  )

describe('SetupSuccessView', () => {
  it('claims the router is live only when it is ready', () => {
    const markup = renderSuccess({ state: 'ready' })
    expect(markup).toContain('Your router is live')
    expect(markup).toContain('Send a test request')
    expect(markup).toContain('http://localhost:8899/v1')
  })

  it('shows a starting state, not live, while the Router comes up', () => {
    const markup = renderSuccess({ state: 'checking' }, 'Setup saved. The Router is starting.')
    expect(markup).toContain('Starting your router')
    expect(markup).toContain('Setup saved. The Router is starting.')
    expect(markup).not.toContain('Your router is live')
    expect(markup).not.toContain('Send a test request')
  })

  it('shows why the Router is not running instead of claiming live', () => {
    const markup = renderSuccess({
      state: 'stopped',
      detail: 'Not running: run `vllm-sr serve` to apply the saved configuration',
    })
    expect(markup).toContain('Your router is not running')
    expect(markup).toContain('Not running: run `vllm-sr serve` to apply the saved configuration')
    expect(markup).not.toContain('Your router is live')
    expect(markup).not.toContain('Apps can call it now')
  })

  it('waits for the ConfigMap sync instead of claiming live on a healthy Router', () => {
    const markup = renderSuccess(
      { state: 'syncing', detail: SETUP_CONFIG_SYNC_DETAIL },
      'Configuration saved to the Kubernetes ConfigMap.',
    )
    expect(markup).toContain('Waiting for the ConfigMap sync')
    expect(markup).toContain(SETUP_CONFIG_SYNC_DETAIL)
    expect(markup).not.toContain('Your router is live')
    expect(markup).not.toContain('Apps can call it now')
  })

  it('shows the warning for a key moved into a new Secret environment entry', () => {
    const markup = renderSuccess({ state: 'ready' }, undefined, [
      {
        code: 'key_environment_restart_required',
        field: 'providers.models[test-model].backend_refs[primary].api_key',
        message: 'the key moved to a new environment entry that the running pods read when they start',
      },
    ])
    expect(markup).toContain('Saved. The Router reports a warning')
    expect(markup).toContain('the key moved to a new environment entry')
  })

  it('shows a superseded setup instead of waiting for its sync forever', () => {
    const markup = renderSuccess({
      state: 'superseded',
      detail: SETUP_CONFIG_SUPERSEDED_DETAIL,
    })
    expect(markup).toContain('Setup was replaced')
    expect(markup).toContain('Setup superseded')
    expect(markup).toContain(SETUP_CONFIG_SUPERSEDED_DETAIL)
    expect(markup).not.toContain('Your router is live')
    expect(markup).not.toContain('Waiting for the ConfigMap sync')
  })
})
