import { readFileSync } from 'node:fs'
import { expect, test } from '@playwright/test'

import { sampleFleet, sampleSession, sampleSessions } from '../src/pages/routingMemorySample'
import { agentSession, apiClientSession } from '../src/pages/routingMemoryTurnFixtures'
import type { SessionView } from '../src/pages/routingMemoryTypes'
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

test('marks harnesses, vendors, decisions and on-prem models with their real fields', async ({
  page,
}) => {
  await mockAuthenticatedAppShell(page)
  await page.goto('/observe/routing-memory?sample=1')

  const sessions = page.getByRole('table', { name: /Sessions with routing memory/ })
  await expect(sessions.getByText('Claude Code').first()).toBeVisible()
  await expect(sessions.getByText('Codex').first()).toBeVisible()
  // A session no harness named came from a plain API client.
  await expect(sessions.getByText('API client').first()).toBeVisible()

  const hero = page.getByRole('region', { name: 'Session' })
  await expect(hero.getByRole('img', { name: 'Claude Code' })).toBeVisible()
  const models = page.getByRole('list', { name: 'Models in this session' })
  await expect(models.getByRole('listitem')).toHaveCount(5)
  await expect(models).toContainText('Claude-Opus-5-5')
  await expect(models).toContainText('Kimi-K3.1-Pro')
  // The sample's configuration serves its Gemma from vLLM.
  await expect(models.getByText('On-prem')).toHaveCount(1)

  // The legend names the rules and fallbacks this session has, and nothing else.
  for (const label of ['Switch budget', 'Minimum dwell', 'Within margin', 'Asked for faster']) {
    await expect(page.getByText(label, { exact: true })).toBeVisible()
  }
  await expect(page.getByText('Fallback · call failed', { exact: true })).toBeVisible()

  const timeline = page.getByRole('group', { name: /Turn timeline/ })
  await timeline.focus()
  await page.keyboard.press('Home')
  for (let turn = 1; turn < 12; turn += 1) await page.keyboard.press('ArrowRight')
  const held = page.getByRole('region', { name: 'Decision at turn 12' })
  await expect(held).toContainText('rule: max_switches')
  await expect(held).toContainText('Held: the session used its switches')
  await expect(held).toContainText('Margin over keep')

  await page.keyboard.press('End')
  await expect(page.getByRole('region', { name: 'Decision at turn 20' })).toContainText(
    'Fallback · call failed',
  )
})

test('plays a session turn by turn, at the speed chosen, and stops at its end', async ({
  page,
}) => {
  await mockAuthenticatedAppShell(page)
  await page.goto('/observe/routing-memory?sample=1')
  await expect(page.getByRole('region', { name: 'Decision at turn 17' })).toBeVisible()

  const playback = page.getByRole('toolbar', { name: 'Session playback' })
  await playback.getByRole('radio', { name: '4×' }).click()
  await playback.getByRole('button', { name: 'Play the session' }).click()
  await expect(playback.getByRole('button', { name: 'Pause playback' })).toBeVisible()
  await expect(page.getByRole('region', { name: 'Decision at turn 18' })).toBeVisible()
  await expect(page.getByRole('region', { name: 'Decision at turn 20' })).toBeVisible()
  await expect(playback.getByRole('button', { name: 'Replay the session' })).toBeVisible()
  await expect(playback.getByRole('slider', { name: 'Turn' })).toHaveAttribute(
    'aria-valuetext',
    'Turn 20 of 20',
  )

  await playback.getByRole('button', { name: 'Previous turn' }).click()
  await expect(page.getByRole('region', { name: 'Decision at turn 19' })).toBeVisible()
  await playback.getByRole('slider', { name: 'Turn' }).fill('3')
  await expect(page.getByRole('region', { name: 'Decision at turn 3' })).toBeVisible()

  // Space in the timeline plays and pauses.
  await page.getByRole('group', { name: /Turn timeline/ }).focus()
  await page.keyboard.press(' ')
  await expect(page.getByRole('region', { name: 'Decision at turn 4' })).toBeVisible()
  await page.keyboard.press(' ')
  await expect(playback.getByRole('button', { name: 'Play the session' })).toBeVisible()
})

test('draws a long session as a window of turns that the mini-map moves', async ({ page }) => {
  await mockAuthenticatedAppShell(page)
  await page.goto('/observe/routing-memory?sample=1&session=sample-long-200')

  await expect(
    page.getByRole('img', { name: 'Routing memory of 200 turns, turns 153 to 200 shown' }),
  ).toBeVisible()
  const overview = page.getByRole('slider', { name: 'Turns shown in the timeline' })
  await expect(overview).toHaveAttribute('aria-valuetext', 'Turns 153 to 200 of 200')
  await overview.focus()
  await page.keyboard.press('Home')
  await expect(overview).toHaveAttribute('aria-valuetext', 'Turns 1 to 48 of 200')
  await expect(
    page.getByRole('img', { name: 'Routing memory of 200 turns, turns 1 to 48 shown' }),
  ).toBeVisible()
  await page.keyboard.press('PageDown')
  await expect(overview).toHaveAttribute('aria-valuetext', 'Turns 49 to 96 of 200')

  // Stepping past the window moves it along.
  await page.getByRole('group', { name: /Turn timeline/ }).focus()
  await page.keyboard.press('End')
  await expect(page.getByRole('region', { name: 'Decision at turn 200' })).toBeVisible()
  await expect(overview).toHaveAttribute('aria-valuetext', /to 200 of 200$/)

  await page.getByRole('button', { name: 'Show every turn' }).click()
  await expect(
    page.getByRole('img', { name: 'Routing memory of 200 turns', exact: true }),
  ).toBeVisible()
})

test('holds still for reduced motion, and flows otherwise', async ({ page }) => {
  await mockAuthenticatedAppShell(page)
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/observe/routing-memory?sample=1&tab=graph')
  await expect(page.locator('[data-motion="reduced"]')).toHaveCount(1)
  await expect(page.getByRole('img', { name: '19 moves between model steps' })).toBeVisible()
  await expect(page.locator('path.animate-flow-dash')).toHaveCount(0)

  await page.emulateMedia({ reducedMotion: 'no-preference' })
  await page.reload()
  await expect(page.locator('[data-motion="full"]')).toHaveCount(1)
  await expect(page.locator('path.animate-flow-dash').first()).toBeAttached()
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
  // The configuration serves the session's Gemma from vLLM, so it reads as on-prem.
  await page.route('**/api/router/config/all', (route) =>
    route.fulfill({
      json: {
        providers: {
          models: [
            { name: 'gemma-4-31b-it', backend_refs: [{ provider: 'vllm' }] },
            { name: 'Claude-Opus-5-5', backend_refs: [{ provider: 'anthropic' }] },
          ],
        },
      },
    }),
  )

  await page.goto('/observe/routing-memory')
  await expect(page.getByRole('table', { name: /Sessions with routing memory/ })).toBeVisible()
  await expect(page.getByRole('img', { name: 'Routing memory of 20 turns' })).toBeVisible()
  await expect(page.getByText('Sample data')).toHaveCount(0)
  await expect(
    page.getByRole('list', { name: 'Models in this session' }).getByText('On-prem'),
  ).toHaveCount(1)

  await page.getByRole('radio', { name: 'Codex', exact: true }).click()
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

test('reads sessions, a session and the fleet over the chosen window, waits out a cold scan and stamps the Router’s last refresh', async ({
  page,
}) => {
  await mockAuthenticatedAppShell(page)
  const asked: URL[] = []
  const session = sampleSession()
  const refreshedAt = new Date(Date.now() - 2 * 60_000).toISOString()
  let coldReads = 2
  await page.route(API, async (route) => {
    const url = new URL(route.request().url())
    asked.push(url)
    if (url.pathname.endsWith('/routing-memory/sessions')) {
      // a window's first reads answer 503 while the Router scans it
      if (coldReads > 0) {
        coldReads -= 1
        await route.fulfill({ status: 503, body: 'routing memory is still reading Router Replay' })
        return
      }
      await route.fulfill({
        json: { sessions: sampleSessions(), next_cursor: null, refreshed_at: refreshedAt },
      })
    } else if (url.pathname.endsWith(`/sessions/${session.summary.session_ref}`)) {
      await route.fulfill({ json: session })
    } else if (url.pathname.endsWith('/routing-memory/fleet')) {
      await route.fulfill({ json: { ...sampleFleet(), refreshed_at: refreshedAt } })
    } else {
      await route.fulfill({ status: 404, body: 'not found' })
    }
  })
  const windows = (path: string) =>
    asked.filter((url) => url.pathname.endsWith(path)).map((url) => url.searchParams.get('since'))

  await page.goto('/observe/routing-memory')
  const window = page.getByRole('radiogroup', { name: 'Time window' })
  await expect(window.getByRole('radio', { name: '24h' })).toHaveAttribute('aria-checked', 'true')
  await expect(page.getByText('Refreshed 2m ago')).toBeVisible({ timeout: 10_000 })
  expect(windows('/routing-memory/sessions').length).toBeGreaterThan(2)
  expect(new Set(windows('/routing-memory/sessions'))).toEqual(new Set(['24h']))
  // the session view is found in the list's window
  await expect
    .poll(() => windows(`/sessions/${session.summary.session_ref}`).length)
    .toBeGreaterThan(0)
  expect(new Set(windows(`/sessions/${session.summary.session_ref}`))).toEqual(new Set(['24h']))

  await window.getByRole('radio', { name: '7d' }).click()
  await expect(page).toHaveURL(/range=7d/)
  await expect.poll(() => windows('/routing-memory/sessions').at(-1)).toBe('7d')
  await expect.poll(() => windows(`/sessions/${session.summary.session_ref}`).at(-1)).toBe('7d')

  await page.getByRole('radio', { name: 'Fleet', exact: true }).click()
  await expect.poll(() => windows('/routing-memory/fleet').at(-1)).toBe('7d')
})

test('draws an unscored turn in two columns with one reason, and folds its records into an expander to copy or open', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write'])
  await mockAuthenticatedAppShell(page)
  const views: SessionView[] = [apiClientSession(), agentSession()]
  await page.route(API, async (route) => {
    const url = new URL(route.request().url())
    const view = views.find((item) =>
      url.pathname.endsWith(`/sessions/${item.summary.session_ref}`),
    )
    if (url.pathname.endsWith('/routing-memory/sessions')) {
      await route.fulfill({
        json: { sessions: views.map((item) => item.summary), next_cursor: null },
      })
    } else if (view) {
      await route.fulfill({ json: view })
    } else if (url.pathname.endsWith('/routing-memory/fleet')) {
      await route.fulfill({ json: sampleFleet() })
    } else {
      await route.fulfill({ status: 404, body: 'not found' })
    }
  })
  await page.setViewportSize({ width: 1440, height: 1200 })

  const [client, agent] = views
  await page.goto(`/observe/routing-memory?session=${client.summary.session_ref}`)
  const detail = page.getByRole('region', { name: 'Decision at turn 1' })
  const note = detail.getByRole('note', { name: 'Not scored: No policy trace' })
  await expect(note).toContainText('unrecorded')
  await expect(note).toContainText("None of this session's turns carries a session-policy trace.")
  await expect(detail.getByRole('note')).toHaveCount(1)
  await expect(detail.getByText('Decision anatomy')).toHaveCount(0)
  await expect(detail.getByText('Margin over keep')).toHaveCount(0)
  // The turn and the counterfactual share a row.
  const turnCard = await detail.getByRole('heading', { name: /Turn 1/ }).boundingBox()
  const costCard = await detail.getByRole('heading', { name: 'Counterfactual' }).boundingBox()
  expect(Math.abs((turnCard?.y ?? 0) - (costCard?.y ?? 100))).toBeLessThan(4)
  expect(costCard?.x ?? 0).toBeGreaterThan((turnCard?.x ?? 0) + 300)

  const records = detail.getByRole('button', { name: /3,993 records/ })
  await expect(records).toContainText('first 20 listed')
  await expect(detail.getByRole('list', { name: 'Replay records of turn 1' })).toHaveCount(0)
  await records.click()
  const list = detail.getByRole('list', { name: 'Replay records of turn 1' })
  await expect(list.getByRole('listitem')).toHaveCount(20)
  const id = client.turns[0].replay_ids[0]
  const short = `${id.slice(0, 8)}…${id.slice(-4)}`
  await expect(list.getByRole('listitem').first()).toContainText(short)
  await list.getByRole('button', { name: `Copy record ${short}` }).click()
  await expect.poll(() => page.evaluate(() => navigator.clipboard.readText())).toBe(id)
  await list.getByRole('link', { name: `Open record ${short}` }).click()
  await expect(page).toHaveURL(new RegExp(`/observe/requests/${id}$`))

  // A scored turn keeps its anatomy, beside the turn once there is room for three columns.
  await page.setViewportSize({ width: 1920, height: 1200 })
  await page.goto(`/observe/routing-memory?session=${agent.summary.session_ref}`)
  const timeline = page.getByRole('group', { name: /Turn timeline/ })
  await timeline.focus()
  await page.keyboard.press('Home')
  await page.keyboard.press('ArrowRight')
  const scored = page.getByRole('region', { name: 'Decision at turn 2' })
  await expect(scored.getByRole('note')).toHaveCount(0)
  const tops = await Promise.all(
    [/Turn 2/, 'Decision anatomy', 'Counterfactual'].map(
      async (name) => (await scored.getByRole('heading', { name }).boundingBox())?.y ?? 0,
    ),
  )
  expect(Math.max(...tops) - Math.min(...tops)).toBeLessThan(4)

  await page.keyboard.press('ArrowRight')
  await page.keyboard.press('ArrowRight')
  const tool = page.getByRole('region', { name: 'Decision at turn 4' })
  await expect(tool.getByRole('note', { name: 'Not scored: No policy trace' })).toContainText(
    "This turn's first request carries no session-policy trace.",
  )
  await expect(tool).toContainText('9 (2)')
})
