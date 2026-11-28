import { expect, test } from '@playwright/test'
import { mockAuthenticatedAppShell } from './support/auth'

const config = {
  version: 'v0.5',
  default_recipe: { name: 'balanced' },
  providers: { models: [{ name: 'backend-a' }, { name: 'backend-b' }] },
  entrypoints: [
    { model_names: ['public/legacy'], recipe: 'default' },
    { model_names: ['public/balanced'], recipe: 'balanced' },
  ],
  recipes: [
    { name: 'default', routing: { decisions: [] } },
    { name: 'balanced', routing: { decisions: [] } },
    { name: 'unbound', routing: { decisions: [] } },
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
  await page.getByRole('option', { name: new RegExp(`^${name === 'default' ? 'Default routing' : name}\\b`) }).click()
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
