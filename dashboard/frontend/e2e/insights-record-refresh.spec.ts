import { expect, test, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell } from './support/auth'

const record = (id: string, model: string) => ({
  id,
  request_id: `request-${id}`,
  timestamp: '2026-12-31T10:00:00Z',
  turn_index: 0,
  decision_tier: 0,
  decision_priority: 0,
  recipe: 'default',
  original_model: 'client-model',
  selected_model: model,
  signals: {},
  lifecycle_state: 'completed',
  response_status: 200,
  duration_ms: 100,
  prompt_tokens: 1,
  completion_tokens: 1,
})

async function detailShell(page: Page) {
  await mockAuthenticatedAppShell(page)
  await page.route('**/api/router/config/all', (route) =>
    route.fulfill({ json: { version: 'v0.5', global: {} } }),
  )
  await page.route('**/api/router/api/v1/observability/replays/models', (route) =>
    route.fulfill({ json: { object: 'list', data: [] } }),
  )
}

test('a delayed previous refresh cannot replace the newest record', async ({ page }) => {
  await detailShell(page)
  let mode: 'initial' | 'stale' | 'fresh' = 'initial'
  let staleEntered = false
  let releaseStale: () => void = () => undefined
  const staleHeld = new Promise<void>((resolve) => {
    releaseStale = resolve
  })

  await page.route('**/api/router/api/v1/observability/replays/record-a', async (route) => {
    if (mode === 'initial') {
      await route.fulfill({ json: record('record-a', 'initial-model') })
      return
    }
    if (mode === 'stale') {
      staleEntered = true
      await staleHeld
      await route.fulfill({ json: record('record-a', 'stale-model') })
      return
    }
    await route.fulfill({ json: record('record-a', 'fresh-model') })
  })

  await page.goto('/observe/requests/record-a')
  await expect(page.getByText('initial-model', { exact: true }).first()).toBeVisible()
  mode = 'stale'
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()
  await expect.poll(() => staleEntered).toBe(true)
  mode = 'fresh'
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()
  await expect(page.getByText('fresh-model', { exact: true }).first()).toBeVisible()

  releaseStale()
  await expect(page.getByText('fresh-model', { exact: true }).first()).toBeVisible()
  await expect(page.getByText('stale-model', { exact: true })).toHaveCount(0)
})

test('a failed refresh keeps the last loaded record and offers retry', async ({ page }) => {
  await detailShell(page)
  let fail = false

  await page.route('**/api/router/api/v1/observability/replays/record-failure', (route) =>
    fail
      ? route.fulfill({ status: 503, body: 'Router unavailable' })
      : route.fulfill({ json: record('record-failure', 'last-known-model') }),
  )

  await page.goto('/observe/requests/record-failure')
  await expect(page.getByText('last-known-model', { exact: true }).first()).toBeVisible()
  fail = true
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()

  await expect(page.getByText('The request could not refresh', { exact: true })).toBeVisible()
  await expect(page.getByText('Failed to fetch insight record: 503')).toBeVisible()
  await expect(page.getByText('last-known-model', { exact: true }).first()).toBeVisible()
  await expect(page.getByRole('button', { name: 'Retry', exact: true })).toBeVisible()
})

test('a not-found refresh clears a retained record', async ({ page }) => {
  await detailShell(page)
  let missing = false

  await page.route('**/api/router/api/v1/observability/replays/record-missing', (route) =>
    missing
      ? route.fulfill({ status: 404, body: 'Not found' })
      : route.fulfill({ json: record('record-missing', 'expired-model') }),
  )

  await page.goto('/observe/requests/record-missing')
  await expect(page.getByText('expired-model', { exact: true }).first()).toBeVisible()
  missing = true
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()

  await expect(page.getByRole('heading', { name: 'Request not found', exact: true })).toBeVisible()
  await expect(page.getByText('expired-model', { exact: true })).toHaveCount(0)
})
