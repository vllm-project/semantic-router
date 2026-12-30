import { expect, test } from '@playwright/test'
import { mockAuthenticatedAppShell } from './support/auth'

const config = {
  version: 'v0.5',
  providers: { models: [{ name: 'backend-a' }, { name: 'backend-b' }] },
  entrypoints: [
    { model_names: ['public/legacy'], recipe: 'default' },
    { model_names: ['public/balanced'], recipe: 'balanced', default: true },
  ],
  recipes: [
    { name: 'default', decisions: [] },
    { name: 'balanced', decisions: [] },
    { name: 'unbound', decisions: [] },
  ],
}

const success = {
  query: 'hello',
  mode: 'dry-run',
  isAccurate: true,
  requestedModel: 'public/legacy',
  recipe: 'default',
  algorithm: 'static',
  matchedSignals: [],
  matchedDecision: 'chosen',
  matchedModels: ['backend-b'],
  selectedModel: 'backend-b',
  recommendedModels: ['backend-a', 'backend-b'],
  selectionStatus: 'selected',
  highlightedPath: ['client', 'decision-chosen', 'model-backend-b'],
  evalTrace: [
    {
      decision_name: 'chosen',
      state: 'true',
      matched: true,
      root_trace: {
        node_type: 'leaf',
        signal_type: 'keyword',
        signal_name: 'greeting',
        state: 'true',
        matched: true,
      },
    },
  ],
}

async function chooseRecipe(page: import('@playwright/test').Page, name: string) {
  await page.getByRole('combobox', { name: 'Recipe', exact: true }).click()
  await page
    .getByRole('option', {
      name: new RegExp(`^${name === 'default' ? 'Default routing' : name}\\b`),
    })
    .click()
}

test.beforeEach(async ({ page }) => {
  await mockAuthenticatedAppShell(page)
  await page.route('**/api/router/config/all', (route) => route.fulfill({ json: config }))
  await page.route('**/api/router/config/global', (route) => route.fulfill({ json: {} }))
  await page.goto('/topology?scope=default')
  await expect(page.getByRole('combobox', { name: 'Recipe', exact: true })).toHaveText(
    'Default routing',
  )
})

test('runs a preview on opening Topology with a single named recipe', async ({ page }) => {
  await page.route('**/api/router/config/all', (route) =>
    route.fulfill({
      json: {
        ...config,
        entrypoints: [config.entrypoints[1]],
        recipes: [{ name: 'balanced', decisions: [] }],
      },
    }),
  )
  await page.route('**/api/topology/test-query', async (route) => {
    const { model, recipe } = route.request().postDataJSON()
    if (model !== 'public/balanced' || recipe !== 'balanced') {
      await route.fulfill({
        status: 409,
        json: { ...success, isAccurate: false, warning: 'recipe scope mismatch' },
      })
      return
    }
    await route.fulfill({ json: { ...success, requestedModel: model, recipe } })
  })

  await page.goto('/topology')
  await page.getByRole('textbox', { name: 'Test a prompt' }).fill('hello')
  const preview = page.waitForResponse((response) =>
    response.url().endsWith('/api/topology/test-query'),
  )
  await page.getByRole('button', { name: 'Run', exact: true }).click()
  const response = await preview
  expect(response.request().postDataJSON()).toMatchObject({
    model: 'public/balanced',
    recipe: 'balanced',
  })
  expect(response.status()).toBe(200)
  await expect(page.getByText('Preview details and decision trace')).toBeVisible()
})

for (const entrypoints of [
  [],
  [{ api: 'systemone', model_names: ['public/systemone'], recipe: 'balanced' }],
]) {
  test(`uses the synthetic Chat entrypoint for both views of a named default (${entrypoints.length ? 'SystemOne-only' : 'no authored entrypoint'})`, async ({
    page,
  }) => {
    await page.route('**/api/router/config/all', (route) =>
      route.fulfill({
        json: {
          ...config,
          entrypoints,
          recipes: [{ name: 'balanced', decisions: [] }],
        },
      }),
    )
    await page.route('**/api/topology/test-query', async (route) => {
      const { model, recipe } = route.request().postDataJSON()
      await route.fulfill({
        status: model === 'vllm-sr/auto' && recipe === 'balanced' ? 200 : 409,
        json: { ...success, requestedModel: model, recipe },
      })
    })

    for (const scope of ['default', 'balanced']) {
      await page.goto(`/topology?scope=${scope}`)
      await expect(page.getByRole('combobox', { name: 'Recipe', exact: true })).toHaveText(
        scope === 'default' ? 'Default routing' : scope,
      )
      await page.getByRole('textbox', { name: 'Test a prompt' }).fill('hello')
      await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeEnabled()
      const preview = page.waitForResponse((response) =>
        response.url().endsWith('/api/topology/test-query'),
      )
      await page.getByRole('button', { name: 'Run', exact: true }).click()
      const response = await preview
      expect(response.request().postDataJSON()).toMatchObject({
        model: 'vllm-sr/auto',
        recipe: 'balanced',
      })
      expect(response.status()).toBe(200)
    }
  })
}

test('sends the selected entrypoint with its own bound recipe', async ({ page }) => {
  const requests: Array<Record<string, unknown>> = []
  await page.route('**/api/topology/test-query', async (route) => {
    const body = route.request().postDataJSON()
    requests.push(body)
    const binding = config.entrypoints.find((entrypoint) =>
      entrypoint.model_names.includes(body.model),
    )
    if (!binding || binding.recipe !== body.recipe) {
      await route.fulfill({
        status: 409,
        json: { ...success, isAccurate: false, warning: 'recipe scope mismatch' },
      })
      return
    }
    await route.fulfill({
      json: { ...success, requestedModel: body.model, recipe: body.recipe, query: body.query },
    })
  })

  await page.getByRole('textbox', { name: 'Test a prompt' }).fill('hello')
  await page.getByRole('button', { name: 'Run', exact: true }).click()
  await expect(page.getByText('Preview details and decision trace')).toBeVisible()
  expect(requests[0]).toMatchObject({ model: 'public/legacy', recipe: 'default', mode: 'dry-run' })
  await expect(page.getByText('recipe scope mismatch')).toHaveCount(0)

  await chooseRecipe(page, 'balanced')
  await page.getByRole('textbox', { name: 'Test a prompt' }).fill('hello again')
  await page.getByRole('button', { name: 'Run', exact: true }).click()
  await expect.poll(() => requests.length).toBe(2)
  expect(requests[1]).toMatchObject({
    model: 'public/balanced',
    recipe: 'balanced',
    mode: 'dry-run',
  })
  await expect(page.getByText('recipe scope mismatch')).toHaveCount(0)
})

test('keeps a switched recipe selected while the URL catches up', async ({ page }) => {
  const picker = page.getByRole('combobox', { name: 'Recipe', exact: true })
  await picker.evaluate((node) => {
    const shown: string[] = []
    Object.assign(window, { shownRecipes: shown })
    new MutationObserver(() => {
      const text = node.textContent ?? ''
      if (shown.at(-1) !== text) shown.push(text)
    }).observe(node, { childList: true, characterData: true, subtree: true })
  })
  const historyLength = await page.evaluate(() => history.length)

  await chooseRecipe(page, 'balanced')
  await expect(page).toHaveURL(/\/topology\?scope=balanced$/)
  await expect(picker).toHaveText('balanced')
  expect(
    await page.evaluate(() => (window as unknown as { shownRecipes: string[] }).shownRecipes),
  ).toEqual(['balanced'])
  expect(await page.evaluate(() => history.length)).toBe(historyLength)
})

test('follows Back and Forward between recipe deep links', async ({ page }) => {
  const picker = page.getByRole('combobox', { name: 'Recipe', exact: true })
  await page.evaluate(() => {
    history.pushState({}, '', '?scope=unbound')
    window.dispatchEvent(new PopStateEvent('popstate'))
  })
  await expect(picker).toHaveText('unbound')
  await chooseRecipe(page, 'balanced')
  await expect(page).toHaveURL(/\?scope=balanced$/)

  await page.goBack()
  await expect(picker).toHaveText('Default routing')
  await page.goForward()
  await expect(picker).toHaveText('balanced')
})

test('applies a recipe deep link once a failed load is retried', async ({ page }) => {
  let available = false
  await page.route('**/api/router/config/all', (route) =>
    available ? route.fulfill({ json: config }) : route.fulfill({ status: 503 }),
  )
  await page.goto('/topology?scope=balanced')
  const retry = page.getByRole('button', { name: 'Retry', exact: true })
  await expect(retry).toBeVisible()
  available = true
  await retry.click()
  await expect(page.getByRole('combobox', { name: 'Recipe', exact: true })).toHaveText('balanced')
})

test('forwards request context and shows the backend decision trace', async ({ page }) => {
  let body: Record<string, unknown> | undefined
  await page.route('**/api/topology/test-query', async (route) => {
    body = route.request().postDataJSON()
    await route.fulfill({ json: { ...success, query: '' } })
  })
  const context = {
    messages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }],
    metadata: { tenant: 'example' },
    tools: [{ type: 'function', function: { name: 'lookup' } }],
  }
  await page.getByText('Request context (optional)').click()
  await page
    .getByRole('textbox', { name: 'Messages, metadata and tools (JSON)' })
    .fill(JSON.stringify(context))
  await page.getByRole('button', { name: 'Run', exact: true }).click()
  await expect(page.getByText('Preview details and decision trace')).toBeVisible()
  await page.getByText('Preview details and decision trace').click()
  await expect(page.getByRole('region', { name: 'Decision trace' })).toContainText('chosen: Match')
  await expect(page.getByRole('region', { name: 'Decision trace' })).toContainText(
    'keyword:greeting',
  )
  await expect(page.getByText('Algorithm: static')).toBeVisible()
  await expect(page.getByText('Candidate pool: backend-a, backend-b')).toBeVisible()
  expect(body).toMatchObject({ ...context, query: '', model: 'public/legacy', recipe: 'default' })
})

test('blocks an unbound recipe and invalid request context', async ({ page }) => {
  const requests: string[] = []
  page.on('request', (request) => {
    if (request.url().includes('/api/topology/test-query')) requests.push(request.url())
  })
  await chooseRecipe(page, 'unbound')
  await page.getByRole('textbox', { name: 'Test a prompt' }).fill('hello')
  await expect(page.getByRole('status')).toContainText('no Chat entrypoint')
  await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeDisabled()
  await chooseRecipe(page, 'default')
  await page.getByText('Request context (optional)').click()
  await page
    .getByRole('textbox', { name: 'Messages, metadata and tools (JSON)' })
    .fill('{"model":"other"}')
  await expect(page.getByRole('status')).toContainText('Unsupported request context field: model')
  await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeDisabled()
  expect(requests).toEqual([])
})

test('shows classifier timeout and unknown policy without a false zero-percent match', async ({
  page,
}) => {
  await page.route('**/api/topology/test-query', (route) =>
    route.fulfill({
      status: 503,
      json: {
        ...success,
        isAccurate: false,
        matchedDecision: null,
        matchedModels: [],
        selectedModel: '',
        selectionStatus: 'unavailable',
        recommendedModels: [],
        highlightedPath: ['client'],
        warning: 'decision unresolved',
        decisionError: 'decision unresolved',
        signalErrors: { 'classifier:intent': 'classifier timed out' },
        appliedUnknownPolicies: { chosen: 'fail_request' },
        evalTrace: [
          {
            decision_name: 'chosen',
            state: 'unknown',
            matched: false,
            confidence: 0,
            on_unknown: 'fail_request',
            root_trace: {
              node_type: 'leaf',
              signal_type: 'classifier',
              signal_name: 'intent',
              state: 'unknown',
              matched: false,
              confidence: 0,
              signal_error: 'classifier timed out',
            },
          },
        ],
      },
    }),
  )
  await page.getByRole('textbox', { name: 'Test a prompt' }).fill('hello')
  await page.getByRole('button', { name: 'Run', exact: true }).click()
  await page.getByText('Preview details and decision trace').click()
  const trace = page.getByRole('region', { name: 'Decision trace' })
  await expect(trace).toContainText('chosen: Unknown')
  await expect(trace).toContainText('Unknown policy: fail_request')
  await expect(trace).toContainText('Error: classifier timed out')
  await expect(trace).not.toContainText('0%')
  await expect(trace).not.toContainText('No match')
})

test('discards an in-flight response after changing scope', async ({ page }) => {
  let release!: () => void
  const gate = new Promise<void>((resolve) => {
    release = resolve
  })
  let completed!: () => void
  const handled = new Promise<void>((resolve) => {
    completed = resolve
  })
  await page.route('**/api/topology/test-query', async (route) => {
    await gate
    await route.fulfill({ json: success })
    completed()
  })
  await page.getByRole('textbox', { name: 'Test a prompt' }).fill('hello')
  const requested = page.waitForRequest('**/api/topology/test-query')
  await page.getByRole('button', { name: 'Run', exact: true }).click()
  await requested
  await chooseRecipe(page, 'unbound')
  release()
  await handled
  await expect(page.getByText('Preview details and decision trace')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeDisabled()
  await chooseRecipe(page, 'default')
  await expect(page.getByText('Preview details and decision trace')).toHaveCount(0)
})

test('clears a completed result when the request changes', async ({ page }) => {
  await page.route('**/api/topology/test-query', (route) => route.fulfill({ json: success }))
  const prompt = page.getByRole('textbox', { name: 'Test a prompt' })
  await prompt.fill('hello')
  await page.getByRole('button', { name: 'Run', exact: true }).click()
  await expect(page.getByText('Preview details and decision trace')).toBeVisible()
  await prompt.fill('different request')
  await expect(page.getByText('Preview details and decision trace')).toHaveCount(0)
})

test('keeps expanded request context usable on a narrow screen', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.route('**/api/topology/test-query', (route) => route.fulfill({ json: success }))
  await page.getByText('Request context (optional)').click()
  await page
    .getByRole('textbox', { name: 'Messages, metadata and tools (JSON)' })
    .fill('{"metadata":{"tenant":"example"}}')
  await page.getByRole('textbox', { name: 'Test a prompt' }).fill('hello')
  await page.getByRole('button', { name: 'Run', exact: true }).click()
  await page.getByText('Preview details and decision trace').click()
  await expect(page.getByRole('region', { name: 'Decision trace' })).toBeVisible()
})
