import { readFileSync } from 'node:fs'
import { expect, test } from '@playwright/test'

import { sampleFleet, sampleSession, sampleSessions } from '../src/pages/routingMemorySample'
import { mockAuthenticatedAppShell } from './support/auth'

const API = '**/api/router/api/v1/observability/routing-memory/**'

test('explains a Router without routing memory and previews it on sample data', async ({
  page,
}) => {
  await mockAuthenticatedAppShell(page)
  await page.route(API, (route) => route.fulfill({ status: 404, body: 'not found' }))

  await page.goto('/observe/routing-memory')
  await expect(page.getByText('This Router does not serve routing memory')).toBeVisible()
  await page.getByRole('button', { name: 'Preview with sample data' }).click()

  await expect(
    page.getByRole('status').filter({ hasText: 'Nothing here comes from this Router' }),
  ).toBeVisible()
  await expect(page.getByRole('img', { name: 'Routing memory of 20 turns' })).toBeVisible()
  // The session opens on its last decision that was not a plain keep.
  await expect(page.getByRole('region', { name: 'Decision at turn 17' })).toBeVisible()

  const timeline = page.getByRole('group', { name: /Turn timeline/ })
  await timeline.focus()
  await page.keyboard.press('Home')
  await expect(page.getByRole('region', { name: 'Decision at turn 1' })).toBeVisible()
  await page.keyboard.press('ArrowRight')
  await expect(page.getByRole('region', { name: 'Decision at turn 2' })).toBeVisible()
  await expect(page.getByRole('tooltip')).toContainText('Turn 2')

  const svgDownload = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Download Turn timeline as SVG' }).click()
  const svg = await svgDownload
  expect(svg.suggestedFilename()).toBe('routing-memory-turn-timeline-sample-6f1c2a.svg')
  const text = readFileSync((await svg.path()) as string, 'utf8')
  expect(text).toContain('<svg')
  expect(text).not.toContain('var(--')
  expect(text).not.toContain('data-export="skip"')

  const pngDownload = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Download Decision anatomy as PNG' }).click()
  expect((await pngDownload).suggestedFilename()).toBe(
    'routing-memory-decision-anatomy-sample-6f1c2a-turn-2.png',
  )

  await page.getByRole('radio', { name: 'Graph', exact: true }).click()
  await expect(
    page.getByRole('img', { name: '4 task segments and 4 moves between them' }),
  ).toBeVisible()
  await expect(page.getByRole('img', { name: '19 moves between model steps' })).toBeVisible()

  await page.getByRole('radio', { name: 'Fleet', exact: true }).click()
  await expect(
    page.getByRole('img', { name: 'Reliability diagram of the feedback and continuity answers' }),
  ).toBeVisible()
  await expect(
    page.getByRole('img', { name: 'Histogram of per-turn regret in US dollars' }),
  ).toBeVisible()
})

test('reads sessions, a session and the fleet from the Router', async ({ page }) => {
  await mockAuthenticatedAppShell(page)
  const asked: URL[] = []
  const session = sampleSession()
  await page.route(API, async (route) => {
    const url = new URL(route.request().url())
    asked.push(url)
    if (url.pathname.endsWith('/routing-memory/sessions')) {
      const harness = url.searchParams.get('harness')
      const sessions = sampleSessions().filter((item) => !harness || item.harness === harness)
      await route.fulfill({ json: { sessions, next_cursor: null } })
    } else if (url.pathname.endsWith(`/sessions/${session.summary.session_ref}`)) {
      await route.fulfill({ json: session })
    } else if (url.pathname.endsWith('/routing-memory/fleet')) {
      await route.fulfill({ json: sampleFleet() })
    } else {
      await route.fulfill({ status: 404, body: 'not found' })
    }
  })

  await page.goto('/observe/routing-memory')
  await expect(page.getByRole('table', { name: /Sessions with routing memory/ })).toBeVisible()
  await expect(page.getByRole('img', { name: 'Routing memory of 20 turns' })).toBeVisible()
  await expect(page.getByText('Sample data')).toHaveCount(0)

  await page.getByRole('radio', { name: 'codex', exact: true }).click()
  await expect
    .poll(() => asked.some((url) => url.searchParams.get('harness') === 'codex'))
    .toBe(true)

  await page.getByRole('radio', { name: 'Fleet', exact: true }).click()
  await expect(
    page.getByRole('img', { name: 'Stickiness savings against session length' }),
  ).toBeVisible()
  expect(
    asked.some(
      (url) =>
        url.pathname.endsWith('/routing-memory/fleet') &&
        url.searchParams.get('group_by') === 'harness',
    ),
  ).toBe(true)
})

test('Refresh in the session view reloads the selected session, not just the list', async ({
  page,
}) => {
  await mockAuthenticatedAppShell(page)
  const session = sampleSession()
  const ref = session.summary.session_ref
  let recorded = false
  let detailReads = 0
  await page.route(API, async (route) => {
    const url = new URL(route.request().url())
    if (url.pathname.endsWith('/routing-memory/sessions')) {
      await route.fulfill({ json: { sessions: sampleSessions(), next_cursor: null } })
    } else if (url.pathname.endsWith(`/sessions/${ref}`)) {
      detailReads += 1
      // The Router records one more turn between the first read and the refresh.
      const turns = recorded ? session.turns : session.turns.slice(0, -1)
      await route.fulfill({ json: { ...session, turns } })
    } else {
      await route.fulfill({ status: 404, body: 'not found' })
    }
  })

  await page.goto(`/observe/routing-memory?session=${encodeURIComponent(ref)}`)
  const turns = session.turns.length
  await expect(
    page.getByRole('img', { name: `Routing memory of ${turns - 1} turns` }),
  ).toBeVisible()

  const readsBefore = detailReads
  recorded = true
  await page.getByRole('button', { name: 'Refresh', exact: true }).click()

  await expect(page.getByRole('img', { name: `Routing memory of ${turns} turns` })).toBeVisible()
  expect(detailReads).toBeGreaterThan(readsBefore)
})
