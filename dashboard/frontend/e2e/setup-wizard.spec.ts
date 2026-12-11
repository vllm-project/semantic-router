import { expect, test, type Page } from '@playwright/test'
import { dashboardSettingsResponse, mockAuthenticatedAppShell } from './support/auth'

const importedConfig = {
  version: 'v0.5',
  providers: {
    defaults: { model: 'remote-model-primary' },
    models: [
      {
        name: 'remote-model-primary',
        backend_refs: [
          {
            name: 'primary',
            endpoint: 'remote-primary.example.com',
            protocol: 'https',
            weight: 100,
          },
        ],
      },
      {
        name: 'remote-model-backup',
        backend_refs: [
          {
            name: 'backup',
            endpoint: 'remote-backup.example.com',
            protocol: 'https',
            weight: 100,
          },
        ],
      },
    ],
  },
  recipes: [
    {
      name: 'default',
      signals: {
        domains: [{ name: 'remote-domain-a' }, { name: 'remote-domain-b' }],
        keywords: [
          {
            name: 'remote-keyword-a',
            operator: 'OR',
            keywords: ['remote-a'],
            case_sensitive: false,
          },
          {
            name: 'remote-keyword-b',
            operator: 'OR',
            keywords: ['remote-b'],
            case_sensitive: false,
          },
        ],
      },
      decisions: [
        {
          name: 'remote-route-primary',
          priority: 900,
          rules: { operator: 'AND', conditions: [] },
          modelRefs: [{ model: 'remote-model-primary', use_reasoning: false }],
        },
        {
          name: 'remote-route-secondary',
          priority: 800,
          rules: { operator: 'AND', conditions: [] },
          modelRefs: [{ model: 'remote-model-backup', use_reasoning: false }],
        },
        {
          name: 'remote-default',
          priority: 100,
          rules: { operator: 'AND', conditions: [] },
          modelRefs: [{ model: 'remote-model-primary', use_reasoning: false }],
        },
      ],
    },
  ],
}

async function mockFirstRunSetup(
  page: Page,
  capabilities: Record<string, Record<string, unknown>> = {},
  platform = '',
  hostMemoryBytes = 0,
) {
  await mockAuthenticatedAppShell(page, {
    capabilities,
    setupState: {
      setupMode: true,
      listenerPort: 8700,
      models: 0,
      decisions: 0,
      hasModels: false,
      hasDecisions: false,
      canActivate: false,
    },
    settings: {
      readonlyMode: false,
      setupMode: true,
      platform,
      envoyUrl: '',
      hostMemoryBytes,
    },
  })
  await page.route(/\/api\/setup\/presets$/, async (route) => {
    await route.fulfill({ status: 200, contentType: 'application/json', body: '[]' })
  })
}

test.describe('Setup wizard activation access', () => {
  test('disables Activate and explains why when the caller cannot deploy', async ({ page }) => {
    await mockFirstRunSetup(page, {
      setup: {
        authorized: false,
        state: 'unauthorized',
        reason: 'permission_required',
        remediation: 'Your role lacks the config.deploy permission.',
      },
    })
    await page.route('**/api/setup/validate', async (route) => {
      const payload = route.request().postDataJSON() as { config: unknown }
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          valid: true,
          config: payload.config,
          models: 1,
          decisions: 1,
          signals: 0,
          canActivate: true,
        }),
      })
    })

    await page.goto('/setup')
    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByRole('button', { name: 'Continue' }).click()
    await expect(page.getByRole('heading', { name: 'Review & activate' })).toBeVisible()

    await expect(page.getByText('Your role lacks the config.deploy permission.')).toBeVisible()
    await expect(page.getByRole('button', { name: 'Activate router' })).toBeDisabled()
  })
})

test.describe('Setup wizard routing import', () => {
  test('validates the default from-scratch config once and reaches ready', async ({ page }) => {
    let validateCallCount = 0
    let validatePayload: Record<string, unknown> | null = null

    // A GPU platform keeps the default decision model, so the payload is the bare scratch config.
    await mockFirstRunSetup(page, {}, 'rocm')

    await page.route('**/api/setup/validate', async (route) => {
      validateCallCount += 1
      validatePayload = route.request().postDataJSON() as Record<string, unknown>
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          valid: true,
          config: validatePayload?.config,
          models: 1,
          decisions: 1,
          signals: 0,
          canActivate: true,
        }),
      })
    })

    await page.goto('/setup')

    await expect(page.getByRole('heading', { name: 'Connect models' })).toBeVisible()
    await page.getByRole('button', { name: 'Continue' }).click()

    await expect(page.getByRole('heading', { name: 'Choose routing' })).toBeVisible()
    await page.getByRole('button', { name: 'Continue' }).click()
    await expect(page.getByRole('heading', { name: 'Decision model' })).toBeVisible()
    await page.getByRole('button', { name: 'Continue' }).click()

    await expect(page.getByRole('heading', { name: 'Review & activate' })).toBeVisible()
    await expect
      .poll(() => validatePayload)
      .toEqual({
        config: {
          providers: {
            defaults: {
              model: 'qwen/qwen3.5-rocm',
            },
            models: [
              {
                name: 'qwen/qwen3.5-rocm',
                provider_model_id: 'qwen/qwen3.5-rocm',
                backend_refs: [
                  {
                    name: 'primary',
                    weight: 100,
                    endpoint: 'vllm:8000',
                    protocol: 'http',
                    provider: 'vllm',
                  },
                ],
              },
            ],
          },
          recipes: [
            {
              name: 'default',
              decisions: [
                {
                  name: 'default-route',
                  description: 'Generated during setup to route all requests to the default model.',
                  priority: 100,
                  rules: { operator: 'AND', conditions: [] },
                  modelRefs: [{ model: 'qwen/qwen3.5-rocm', use_reasoning: false }],
                },
              ],
            },
          ],
        },
      })
    await expect(page.getByText('Ready', { exact: true })).toBeVisible()
    await page.waitForTimeout(300)
    await expect.poll(() => validateCallCount).toBe(1)
  })

  test('imports a remote config and carries it into review', async ({ page }) => {
    const remoteURL =
      'https://raw.githubusercontent.com/vllm-project/semantic-router/main/config/recipes/balance/config.yaml'

    let importPayload: Record<string, unknown> | null = null
    let validatePayload: Record<string, unknown> | null = null

    await mockFirstRunSetup(page)

    await page.route('**/api/setup/import-remote', async (route) => {
      importPayload = route.request().postDataJSON() as Record<string, unknown>
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          config: importedConfig,
          models: 2,
          decisions: 3,
          signals: 4,
          canActivate: true,
          sourceUrl: remoteURL,
        }),
      })
    })

    await page.route('**/api/setup/validate', async (route) => {
      validatePayload = route.request().postDataJSON() as Record<string, unknown>
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          valid: true,
          config: importedConfig,
          models: 2,
          decisions: 3,
          signals: 4,
          canActivate: true,
        }),
      })
    })

    await page.goto('/setup')

    await expect(page.getByRole('heading', { name: 'Connect models' })).toBeVisible()
    await page.getByRole('button', { name: 'Continue' }).click()

    await expect(page.getByRole('heading', { name: 'Choose routing' })).toBeVisible()
    await expect(page.getByRole('radio', { name: /Starter routing/i })).toHaveCount(0)
    await expect(page.getByRole('radio', { name: /Safety baseline/i })).toHaveCount(0)
    await expect(page.getByRole('radio', { name: /Coding \+ general/i })).toHaveCount(0)
    await expect(page.getByRole('radio', { name: /From scratch/i })).toBeVisible()
    await expect(page.getByRole('radio', { name: /From remote/i })).toBeVisible()

    await page.getByRole('radio', { name: /From remote/i }).click()
    await expect(page.getByLabel('Remote config URL')).toHaveValue(remoteURL)
    await page.getByRole('button', { name: 'Import', exact: true }).click()

    await expect.poll(() => importPayload).toEqual({ url: remoteURL })
    await expect(page.getByText('2 models · 3 decisions · 4 signals')).toBeVisible()

    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByRole('button', { name: 'Continue' }).click()

    await expect(page.getByRole('heading', { name: 'Review & activate' })).toBeVisible()
    // The imported config carries over as is; on a CPU-only instance the wizard
    // adds the recommended decision model because the config names none.
    await expect
      .poll(() => validatePayload)
      .toEqual({
        config: {
          ...importedConfig,
          global: {
            model_catalog: {
              deployments: {
                'vela3-1-fast': expect.objectContaining({ artifact: 'vllm-sr/vela3.1-fast' }),
              },
              system: { decision_model: { deployment: 'vela3-1-fast' } },
            },
          },
        },
      })
    await page.getByRole('button', { name: /config\.yaml/ }).click()
    await expect(page.getByText('remote-default')).toBeVisible()
  })

  test('renders the calm setup frame without a WebGL scene', async ({ page }) => {
    await mockFirstRunSetup(page)
    await page.emulateMedia({ reducedMotion: 'reduce' })

    await page.goto('/setup')

    await expect(page.getByRole('heading', { name: 'Set up your router' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Toggle theme' })).toBeVisible()
    // three.js marks the canvases it renders into.
    await expect(page.locator('canvas[data-engine]')).toHaveCount(0)
  })

  test('validates forward stepper navigation and supports directional keyboard focus', async ({
    page,
  }) => {
    await mockFirstRunSetup(page)
    await page.route(/\/api\/setup\/presets$/, async (route) => {
      await route.fulfill({ status: 200, contentType: 'application/json', body: '[]' })
    })
    await page.route('**/api/setup/validate', async (route) => {
      const payload = route.request().postDataJSON() as { config: Record<string, unknown> }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          valid: true,
          config: payload.config,
          models: 1,
          decisions: 1,
          signals: 0,
          canActivate: true,
        }),
      })
    })

    await page.goto('/setup')

    const modelName = page.getByLabel('Model name')
    await modelName.fill('')
    const firstStep = page.getByRole('button', { name: 'Step 1: Connect models' })
    await expect(firstStep).toHaveAttribute('aria-current', 'step')
    await firstStep.focus()
    await page.keyboard.press('End')
    const reviewStep = page.getByRole('button', { name: 'Step 4: Review & activate' })
    await expect(reviewStep).toBeFocused()
    await page.keyboard.press('Enter')

    await expect(firstStep).toHaveAttribute('aria-current', 'step')
    await expect(modelName).toHaveAttribute('aria-invalid', 'true')
    await expect(modelName).toBeFocused()

    await modelName.fill('qwen/qwen3.5-rocm')
    await firstStep.focus()
    await page.keyboard.press('End')
    await page.keyboard.press('Enter')
    await expect(page.getByRole('heading', { name: 'Review & activate' })).toBeVisible()
    await expect(reviewStep).toHaveAttribute('aria-current', 'step')
  })

  test('bounds model cards and makes removal confirmable and undoable', async ({ page }) => {
    await mockFirstRunSetup(page)
    await page.route(/\/api\/setup\/presets$/, async (route) => {
      await route.fulfill({ status: 200, contentType: 'application/json', body: '[]' })
    })

    await page.goto('/setup')

    const addModel = page.getByRole('button', { name: 'Add model' })
    for (let index = 0; index < 4; index += 1) {
      await addModel.click()
    }
    await expect(page.getByText('5 models', { exact: true })).toBeVisible()
    await expect(page.getByText('Page 2 of 2')).toBeVisible()

    await page.getByRole('button', { name: 'Remove model 5' }).click()
    const dialog = page.getByRole('alertdialog', { name: 'Remove this model?' })
    await expect(dialog).toBeVisible()
    await dialog.getByRole('button', { name: 'Remove model', exact: true }).click()

    await expect(page.getByText('4 models', { exact: true })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Undo' })).toBeVisible()
    await page.getByRole('button', { name: 'Undo' }).click()
    await expect(page.getByText('5 models', { exact: true })).toBeVisible()

    await page.getByLabel('Find a model').fill('8004')
    await expect(page.getByText('1 of 5 models')).toBeVisible()
  })

  test('shows retry states for preset catalog and remote import failures', async ({ page }) => {
    await mockFirstRunSetup(page)
    let presetCalls = 0
    await page.route(/\/api\/setup\/presets$/, async (route) => {
      presetCalls += 1
      if (presetCalls <= 2) {
        await route.fulfill({ status: 503, body: 'preset service unavailable' })
        return
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify([
          {
            id: 'balanced',
            label: 'Balanced Mixture',
            summary: 'Compose a balanced heterogeneous model fleet.',
            required_models: [{ name: 'qwen/qwen3.5-rocm', role: 'general' }],
            recipe_url: 'https://example.com/balanced.yaml',
          },
        ]),
      })
    })
    let importCalls = 0
    await page.route('**/api/setup/import-remote', async (route) => {
      importCalls += 1
      if (importCalls === 1) {
        await route.fulfill({ status: 502, body: 'remote temporarily unavailable' })
        return
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          config: importedConfig,
          models: 2,
          decisions: 3,
          signals: 4,
          canActivate: true,
          sourceUrl: 'https://example.com/config.yaml',
        }),
      })
    })

    await page.goto('/setup')
    await page.getByRole('button', { name: 'Continue' }).click()

    await expect(page.getByText('Starter architectures unavailable')).toBeVisible()
    await page.getByRole('button', { name: 'Retry presets' }).click()
    await expect(page.getByRole('radio', { name: /Balanced Mixture/ })).toBeVisible()

    await page.getByRole('radio', { name: /From remote/ }).click()
    await page.getByLabel('Remote config URL').fill('https://example.com/config.yaml')
    await page.getByRole('button', { name: 'Import', exact: true }).click()
    await expect(page.getByText('remote temporarily unavailable')).toBeVisible()
    await page.getByRole('button', { name: 'Retry import' }).click()
    await expect(page.getByText('Remote config ready')).toBeVisible()
  })

  // The frontend half of the #2795 contract.
  //
  // Activation ends setup mode by rewriting the router config, and the
  // dashboard is not restarted. This drives the wizard to activation against a
  // backend whose /api/setup/state flips at that moment, and checks the shell
  // leaves /setup and stays off it.
  //
  // The API is mocked, so this covers the frontend only. That the real backend
  // flips within one request is proved by the Go tests.
  test('leaves the setup wizard once activation clears setup mode', async ({ page }) => {
    let setupMode = true
    let setupStateRequestCount = 0
    let activateRequestCount = 0

    await mockFirstRunSetup(page)

    // mockFirstRunSetup registered a fixed /api/setup/state. Drop it rather
    // than rely on later-registration-wins, so this handler is the one used.
    await page.unroute('**/api/setup/state')
    await page.route('**/api/setup/state', async (route) => {
      setupStateRequestCount += 1
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          setupMode,
          listenerPort: 8700,
          models: setupMode ? 0 : 1,
          decisions: setupMode ? 0 : 1,
          hasModels: !setupMode,
          hasDecisions: !setupMode,
          canActivate: !setupMode,
        }),
      })
    })

    await page.route('**/api/setup/validate', async (route) => {
      const payload = route.request().postDataJSON() as {
        config: Record<string, unknown>
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          valid: true,
          config: payload.config,
          models: 1,
          decisions: 1,
          signals: 0,
          canActivate: true,
        }),
      })
    })

    await page.route('**/api/setup/activate', async (route) => {
      activateRequestCount += 1
      // What the fix guarantees: stripping setup.mode takes effect at once, so
      // the next read reports false with no restart in between.
      setupMode = false
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          status: 'success',
          setupMode: false,
          message: 'Setup activated successfully.',
        }),
      })
    })

    await page.goto('/setup')

    await expect(page.getByRole('heading', { name: 'Connect models' })).toBeVisible()
    await page.getByRole('button', { name: 'Continue' }).click()

    await expect(page.getByRole('heading', { name: 'Choose routing' })).toBeVisible()
    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByRole('button', { name: 'Continue' }).click()

    await expect(page.getByRole('heading', { name: 'Review & activate' })).toBeVisible()

    const activate = page.getByRole('button', { name: 'Activate router' })
    await expect(activate).toBeEnabled()
    await activate.click()

    await expect.poll(() => activateRequestCount).toBe(1)
    await expect(page.getByRole('heading', { name: 'Your router is live' })).toBeVisible()
    await page.getByRole('button', { name: 'Go to dashboard' }).click()
    // The wizard re-reads setup state before it leaves, so the shell decides
    // from the new value, not the one loaded on first render.
    await expect.poll(() => setupStateRequestCount).toBeGreaterThanOrEqual(2)

    await expect(page).toHaveURL(/\/$/, { timeout: 12000 })

    // Before the fix the reread still said true and the shell bounced back to
    // /setup. Give that bounce a chance to happen and assert it does not.
    await page.waitForTimeout(300)
    await expect(page).not.toHaveURL(/\/setup$/)
    await expect(page.getByRole('heading', { name: 'Review & activate' })).toHaveCount(0)
  })
})

test.describe('Setup wizard decision model', () => {
  test('allows activation when an older settings response omits memory metadata', async ({
    page,
  }) => {
    await mockFirstRunSetup(page)
    await page.route('**/api/settings', async (route) => {
      await route.fulfill({
        json: dashboardSettingsResponse({ setupMode: true, hostMemoryBytes: undefined }),
      })
    })
    await page.route('**/api/setup/validate', async (route) => {
      const payload = route.request().postDataJSON() as { config: unknown }
      await route.fulfill({
        json: {
          valid: true,
          config: payload.config,
          models: 1,
          decisions: 1,
          signals: 0,
          canActivate: true,
        },
      })
    })

    await page.goto('/setup')
    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByRole('button', { name: 'Continue' }).click()

    const choices = page.getByRole('radiogroup', { name: 'Decision model' })
    await expect(choices.getByRole('radio', { checked: true })).toContainText('Vela 3.1 fast')
    await page.getByRole('button', { name: 'Continue' }).click()
    await expect(page.getByRole('button', { name: 'Activate router' })).toBeEnabled()
    await expect(page.getByText('Read-only dashboard', { exact: true })).toHaveCount(0)
  })

  test('recommends a CPU-friendly decision model when the dashboard has no GPU platform', async ({
    page,
  }) => {
    await mockFirstRunSetup(page)

    await page.goto('/setup')
    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByRole('button', { name: 'Continue' }).click()

    await expect(page.getByRole('heading', { name: 'Decision model' })).toBeVisible()
    await expect(page.getByText('Recommended for CPU').first()).toBeVisible()
    await expect(
      page
        .getByRole('radiogroup', { name: 'Decision model' })
        .getByRole('radio', { checked: true }),
    ).toHaveCount(1)
  })

  test('preselects the largest CPU model that fits the host memory', async ({ page }) => {
    // A 7.7 GiB Docker host: Vela 3.1 fast needs 15 GiB, the pico models 2 and 3 GiB.
    await mockFirstRunSetup(page, {}, '', 8_268_021_760)

    await page.goto('/setup')
    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByRole('button', { name: 'Continue' }).click()

    const choices = page.getByRole('radiogroup', { name: 'Decision model' })
    await expect(choices.getByRole('radio', { checked: true })).toContainText('Vela 3.1 pico 380M')
    await expect(page.getByText("this host's 7.7 GiB of memory are marked")).toBeVisible()
    await page.getByRole('button', { name: /Other decision models/ }).click()
    await expect(
      choices
        .getByRole('radio', { name: /Vela 3\.1 fast/ })
        .getByLabel('Needs 15 GiB; this host has 7.7 GiB'),
    ).toBeVisible()
  })
})
