import { expect, test } from '@playwright/test'

import type { RunResponse, RunSummary } from '../src/pages/insightsRunTypes'
import { mockAuthenticatedAppShell } from './support/auth'

const RAW_SESSION = 'shared-auth-cache'
const REPLAYS = '/api/router/api/v1/observability/replays'
const ADMIN_PROMPT = 'Confidential admin task that a Viewer must not receive'

const adminUser = {
  id: 'user-admin',
  email: 'admin@example.com',
  name: 'Admin User',
  role: 'admin',
  permissions: ['evaluation.read', 'replay.read', 'requests.content.read'],
}

const viewerUser = {
  id: 'user-viewer',
  email: 'viewer@example.com',
  name: 'Viewer User',
  role: 'viewer',
  permissions: ['evaluation.read', 'replay.read'],
}

const downgradedUser = {
  ...viewerUser,
  id: adminUser.id,
  email: adminUser.email,
  name: 'Access Changed',
}

function runFor(identity: 'admin' | 'viewer'): RunResponse {
  const summary: RunSummary = {
    session_id: `key_${identity}:${RAW_SESSION}`,
    session_name: identity === 'admin' ? 'Administrator session' : 'Viewer session',
    harness: 'opencode',
    prompt: identity === 'admin' ? ADMIN_PROMPT : '',
    started_at: '2026-11-19T02:36:38Z',
    ended_at: '2026-11-19T02:36:42Z',
    duration_ms: 4_000,
    calls: 0,
    agents: [],
    models: [],
    outcome: { status: 'answered', tool_results: 0, tool_failures: 0 },
    cost: {
      unpriced_records: 0,
      unpriced_router_calls: 0,
      prompt_tokens: 0,
      completion_tokens: 0,
    },
  }
  return { object: 'router_replay.run', run: summary, calls: [] }
}

test('a later identity does not reuse the previous identity Replay cache', async ({ page }) => {
  await mockAuthenticatedAppShell(page, { user: adminUser })
  let identity: 'admin' | 'viewer' = 'admin'
  let lookupReads = 0
  let runReads = 0

  await page.route(`${REPLAYS}/runs*`, async (route) => {
    lookupReads += 1
    const run = runFor(identity).run
    await route.fulfill({
      json: {
        object: 'router_replay.runs',
        count: 1,
        total: 1,
        limit: 20,
        offset: 0,
        has_more: false,
        data: [run],
      },
    })
  })
  await page.route(`${REPLAYS}/run?*`, async (route) => {
    runReads += 1
    await route.fulfill({ json: runFor(identity) })
  })
  await page.route(`${REPLAYS}/models`, (route) =>
    route.fulfill({ json: { object: 'list', data: [] } }),
  )
  await page.route('**/api/auth/logout-cache-boundary', (route) =>
    route.fulfill({ status: 401, body: 'Unauthorized' }),
  )
  await page.route('**/api/auth/login', async (route) => {
    identity = 'viewer'
    await route.fulfill({
      json: { token: 'viewer-token', user: viewerUser },
    })
  })

  await page.goto(`/observe/runs?session=${RAW_SESSION}`)
  await expect(page.getByRole('heading', { level: 1 })).toContainText('Administrator session')
  await expect.poll(() => lookupReads).toBe(1)
  await expect.poll(() => runReads).toBe(1)
  await page.getByRole('button', { name: 'Read the task' }).click()
  await expect(page.getByRole('dialog')).toContainText(ADMIN_PROMPT)
  await page.keyboard.press('Escape')

  await page.evaluate(() => fetch('/api/auth/logout-cache-boundary'))
  await expect(page).toHaveURL(/\/login$/)
  await expect(page.getByRole('heading', { name: 'Welcome back', exact: true })).toBeVisible()
  await page.getByLabel('Email').fill(viewerUser.email)
  await page.getByLabel('Password').fill('viewer-password')
  await page.getByRole('button', { name: 'Sign in', exact: true }).click()

  await expect(page).toHaveURL(new RegExp(`/observe/runs\\?session=${RAW_SESSION}$`), {
    timeout: 12_000,
  })
  await expect(page.getByRole('heading', { level: 1 })).toContainText('Viewer session')
  await expect(page.locator('body')).not.toContainText(ADMIN_PROMPT)
  await expect(page.getByRole('button', { name: 'Read the task' })).toHaveCount(0)
  await expect.poll(() => lookupReads).toBe(2)
  await expect.poll(() => runReads).toBe(2)
})

test('a role and permission refresh remounts the previous Replay view', async ({ page }) => {
  await mockAuthenticatedAppShell(page, {
    user: adminUser,
  })
  let user = adminUser
  let identity: 'admin' | 'viewer' = 'admin'
  let lookupReads = 0
  let runReads = 0

  await page.route('**/api/auth/me', (route) => route.fulfill({ json: { user } }))
  await page.route('**/api/v1/capabilities', (route) =>
    route.fulfill({ status: 503, body: 'Capabilities unavailable' }),
  )
  await page.route(`${REPLAYS}/runs*`, async (route) => {
    lookupReads += 1
    await route.fulfill({
      json: {
        object: 'router_replay.runs',
        count: 1,
        total: 1,
        limit: 20,
        offset: 0,
        has_more: false,
        data: [runFor(identity).run],
      },
    })
  })
  await page.route(`${REPLAYS}/run?*`, async (route) => {
    runReads += 1
    await route.fulfill({ json: runFor(identity) })
  })
  await page.route(`${REPLAYS}/models`, (route) =>
    route.fulfill({ json: { object: 'list', data: [] } }),
  )

  await page.goto(`/observe/runs?session=${RAW_SESSION}`)
  await expect(page.getByRole('heading', { level: 1 })).toContainText('Administrator session')
  await expect.poll(() => lookupReads).toBe(1)
  await expect.poll(() => runReads).toBe(1)

  await page.evaluate(() => {
    history.pushState(null, '', '/observe/evaluations')
    window.dispatchEvent(new PopStateEvent('popstate'))
  })
  await expect(
    page.getByRole('heading', { name: 'Unable to check Evaluation access', exact: true }),
  ).toBeVisible()

  user = downgradedUser
  identity = 'viewer'
  await page.getByRole('button', { name: 'Refresh access', exact: true }).click()
  await expect(page.getByRole('button', { name: /Access Changed/ })).toBeVisible()

  await page.goBack()
  await expect(page).toHaveURL(new RegExp(`/observe/runs\\?session=${RAW_SESSION}$`))
  await expect(page.getByRole('heading', { level: 1 })).toContainText('Viewer session')
  await expect(page.locator('body')).not.toContainText(ADMIN_PROMPT)
  await expect.poll(() => lookupReads).toBe(2)
  await expect.poll(() => runReads).toBe(2)
})
