import { expect, test } from '@playwright/test'

import {
  REPLAY_RECORDS,
  REPLAY_RUN,
  REPLAY_SESSION,
  mockSessionReplay,
} from './support/sessionReplay'

const replayPath = `/observe/runs?session=${encodeURIComponent(REPLAY_SESSION.replace(/^key_[^:]*:/, ''))}&replay=1`

test('the Agent runs tab is Sessions now: keyed identities, and a replay for each session', async ({
  page,
}) => {
  await mockSessionReplay(page)
  await page.goto('/observe/requests?tab=runs&range=all')

  await expect(page).toHaveURL(/tab=sessions/)
  await expect(page.getByRole('tab', { name: 'Sessions' })).toHaveAttribute('aria-selected', 'true')
  await expect(page.getByRole('tab', { name: 'Agent runs' })).toHaveCount(0)
  await expect(page.getByText('1–2 of 2 sessions')).toBeVisible()
  // the same windows as the Memory page, and no all-time scan
  const windows = page.getByRole('radiogroup', { name: 'Time range' }).getByRole('radio')
  await expect(windows).toHaveText(['24h', '7d', '30d'])
  await expect(page.getByText('router-keyed', { exact: true })).toHaveCount(1)

  await page.getByRole('button', { name: /^Replay the routing of session 3f0b9c1e/ }).click()
  await expect(page).toHaveURL(/\/observe\/runs\?session=.*&replay=1$/)
  await expect(page.getByRole('region', { name: 'Routing replay' })).toBeVisible()
})

test('plays a session’s requests through the Router’s stages and steps them from the keyboard', async ({
  page,
}) => {
  const reads: URLSearchParams[] = []
  await mockSessionReplay(page, { reads })
  await page.goto(replayPath)

  const replay = page.getByRole('region', { name: 'Routing replay' })
  await expect(replay).toHaveAttribute('data-playing', 'true')
  // the records load in their lean form, a page of the session at a time
  await expect.poll(() => reads.length).toBeGreaterThan(0)
  expect(
    reads.every(
      (query) => query.get('showDetails') === 'false' && query.get('session_id') === REPLAY_SESSION,
    ),
  ).toBe(true)

  await replay.press('Space')
  await expect(replay).not.toHaveAttribute('data-playing')
  await replay.press('Home')
  await expect(replay).toHaveAttribute('data-request', '0')

  // the first instruction: six questions answered, its fresh gate passed
  await page.getByRole('button', { name: /^Signals: 6 answered/ }).click()
  const detail = page.locator('[data-replay-detail="signals"]')
  await expect(detail.locator('[data-question-state="answered"]')).toHaveCount(6)
  await expect(detail.locator('[data-question="continuity"]')).toContainText('new 97%')
  await page.getByRole('button', { name: /^Session policy:/ }).click()
  await expect(page.locator('[data-replay-detail="policy"]')).toContainText('Fresh gate · observe')

  // a held tool turn skips its signals
  await replay.press('Shift+ArrowRight')
  await expect(replay).toHaveAttribute('data-request', '1')
  await expect(
    page.getByRole('button', { name: /^Signals: held tool turn, skipped/ }),
  ).toBeVisible()

  // the re-ask: a cue, a switch up, and a 500 that the fallback served
  for (let step = 0; step < 4; step += 1) await replay.press(']')
  await expect(replay).toHaveAttribute('data-request', '5')
  await page
    .getByRole('button', { name: /^Upstream call: 2 attempts · served by Kimi-K3.1-Pro/ })
    .click()
  const upstream = page.locator('[data-replay-detail="upstream"]')
  await expect(upstream.locator('[data-attempt-status]')).toHaveCount(2)
  await expect(upstream.locator('[data-attempt="1"]')).toHaveAttribute('data-attempt-status', '500')
  await expect(upstream.locator('[data-attempt="2"]')).toHaveAttribute('data-attempt-status', '200')
  await expect(upstream).toContainText('keeps off anthropic after 500')

  // arrow keys step stages; past the last one they carry on to the next request
  await page.getByRole('button', { name: /^Memory update:/ }).click()
  await replay.focus()
  await replay.press('ArrowRight')
  await expect(replay).toHaveAttribute('data-request', '6')

  // the strip moves the replay too
  const strip = page.getByRole('slider', { name: 'Request in the replay' })
  await strip.press('End')
  await expect(strip).toHaveAttribute('aria-valuenow', '11')
  await expect(replay).toHaveAttribute('data-request', '10')

  // a record with stage times paces each stage by them and shows where the time went
  await page.getByRole('button', { name: /^Upstream call: .*1\.11s to first byte$/ }).click()
  const timed = page.locator('[data-replay-detail="upstream"]')
  await expect(timed.locator('[data-waterfall]')).toHaveCount(8)
  await page
    .getByRole('button', { name: /^Signals: 6 answered · 2 not asked · 1 cue, 413ms$/ })
    .click()
  await expect(
    page.locator('[data-replay-detail="signals"] [data-question-state="skipped"]'),
  ).toHaveCount(2)
})

test('shows no text a person or model wrote, even if a Router sent it', async ({ page }) => {
  const canary = 'PRIVATE-CANARY-2219'
  const records = REPLAY_RECORDS.map((record) => ({
    ...record,
    prompt: canary,
    request_body: canary,
    response_body: canary,
    session_name: canary,
    tool_trace: { steps: [{ type: 'user_input', text: canary }] },
  }))
  await mockSessionReplay(page, { records })
  await page.goto(replayPath)
  const replay = page.locator('#session-replay')
  await expect(replay.getByRole('button', { name: /^Signals: 6 answered/ })).toBeVisible()
  await replay.getByRole('button', { name: /^Signals:/ }).click()
  await expect(replay).not.toContainText(canary)
})

test('steps without travel under reduced motion', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await mockSessionReplay(page)
  await page.goto(replayPath)
  const replay = page.getByRole('region', { name: 'Routing replay' })
  await expect(replay).toHaveAttribute('data-playing', 'true')
  await expect
    .poll(async () => replay.getAttribute('data-stage'), { timeout: 5000 })
    .not.toBe('memory')
  await replay.press('Space')
  await replay.press('Home')
  await expect(replay).toHaveAttribute('data-stage', 'memory')
  await replay.press('ArrowRight')
  await expect(replay).toHaveAttribute('data-stage', 'signals')
  await replay.press('ArrowLeft')
  await expect(replay).toHaveAttribute('data-stage', 'memory')
})

test('links a session’s replay to its Memory view once the Router names the session there', async ({
  page,
}) => {
  await mockSessionReplay(page, {
    run: {
      ...REPLAY_RUN,
      run: {
        ...REPLAY_RUN.run,
        routing_memory_ref: '5be0c3d1a2b4c6d8',
        ended_at: new Date(Date.now() - 3 * 86_400_000).toISOString(),
      },
    },
  })
  await page.goto(replayPath)
  const link = page.getByRole('link', { name: 'Open this session in Memory' })
  // three days old: the shortest window that lists it is the week
  await expect(link).toHaveAttribute(
    'href',
    '/observe/routing-memory?session=5be0c3d1a2b4c6d8&range=7d',
  )
})

test('shows no Memory link for a Router that does not name the session there', async ({ page }) => {
  await mockSessionReplay(page)
  await page.goto(replayPath)
  await expect(page.getByRole('region', { name: 'Routing replay' })).toBeVisible()
  await expect(page.getByRole('link', { name: 'Open this session in Memory' })).toHaveCount(0)
})
