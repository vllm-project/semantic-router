import { mkdirSync } from 'node:fs'
import { expect, test, type Page } from '@playwright/test'

// Opt-in acceptance of `vllm-sr serve --recipe` against a running stack whose
// sources are mock providers: the first administrator, connections, every
// level bound and tested, a routing preview, activation and the connect page.
// RECIPE_SETUP_LIVE_URL is the Dashboard; the sources are OpenAI-compatible
// endpoints, one that wants RECIPE_SETUP_GATEWAY_KEY and one with no key.
const dashboard = process.env.RECIPE_SETUP_LIVE_URL ?? ''
const gatewayURL = process.env.RECIPE_SETUP_GATEWAY_URL ?? ''
const gatewayKey = process.env.RECIPE_SETUP_GATEWAY_KEY ?? ''
const localURL = process.env.RECIPE_SETUP_LOCAL_URL ?? ''
const shots = process.env.RECIPE_SETUP_SHOTS ?? 'test-results/recipe-setup-live/shots'

test.skip(
  !dashboard,
  'Set RECIPE_SETUP_LIVE_URL to a Dashboard that `vllm-sr serve --recipe` started.',
)

async function shot(page: Page, name: string) {
  mkdirSync(shots, { recursive: true })
  await page.waitForTimeout(400)
  await page.screenshot({ path: `${shots}/${name}.png` })
}

async function addSource(
  page: Page,
  { provider, name, url, key }: { provider: string; name: string; url: string; key?: string },
  capture?: string,
) {
  await page.getByTestId('recipe-setup-add-connection').click()
  await page.getByPlaceholder(/Search \d+ providers/).fill(provider)
  await page.getByRole('option', { name: provider, exact: true }).click()
  await page.locator('#recipe-setup-connection-name').fill(name)
  await page.locator('#recipe-setup-connection-url').fill(url)
  if (key) await page.locator('#recipe-setup-connection-key').fill(key)
  if (capture) await shot(page, capture)
  await page.getByTestId('recipe-setup-save-connection').click()
  await expect(
    page.getByTestId(`connection-${name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`),
  ).toBeVisible()
}

async function bind(
  page: Page,
  slot: string,
  { source, model, vision = false }: { source: string; model: string; vision?: boolean },
  capture?: string,
) {
  const row = page.getByTestId(`slot-${slot}`)
  await row.getByRole('button', { name: /^(Bind|Change)$/ }).click()
  await page
    .locator('#bind-connection')
    .selectOption(source.toLowerCase().replace(/[^a-z0-9]+/g, '-'))
  await page.locator('#bind-model').fill(model)
  await page.locator('#bind-context').fill('131072')
  if (vision) await page.getByLabel('Reads images').check()
  if (capture) await shot(page, capture)
  await page.getByTestId('recipe-setup-bind').click()
  await expect(row.getByTestId('slot-state')).not.toHaveText(/Not bound|Not tested/, {
    timeout: 60000,
  })
}

test('a recipe goes from serve --recipe to a live Router its agent connects to', async ({
  page,
}) => {
  test.setTimeout(15 * 60 * 1000)
  await page.goto(dashboard)

  await expect(page.locator('#bootstrap-name')).toBeVisible({ timeout: 60000 })
  await page.locator('#bootstrap-name').fill('Ada Admin')
  await page.getByRole('button', { name: 'Next' }).click()
  await page.locator('#bootstrap-email').fill('admin@example.com')
  await page.getByRole('button', { name: 'Next' }).click()
  await page.locator('#bootstrap-password').fill('e2e-Password-1234')
  await shot(page, '01-create-admin')
  await page.getByRole('button', { name: 'Create admin and continue' }).click()

  await expect(page.getByTestId('recipe-setup')).toBeVisible({ timeout: 60000 })
  await expect(page.getByRole('heading', { name: 'Overview', exact: true })).toBeVisible()
  await shot(page, '02-overview')

  await page.getByRole('button', { name: 'Connect your sources' }).click()
  await expect(page.getByRole('heading', { name: 'Connections', exact: true })).toBeVisible()
  await addSource(
    page,
    { provider: 'OpenAI Compatible', name: 'Lab gateway', url: gatewayURL, key: gatewayKey },
    '04-add-source',
  )
  await addSource(page, { provider: 'vLLM', name: 'Local vLLM', url: localURL })
  await addSource(page, {
    provider: 'OpenAI Compatible',
    name: 'Broken gateway',
    url: gatewayURL,
    key: 'not-the-key',
  })
  await shot(page, '03-connections')

  await page.getByRole('button', { name: 'Continue' }).click()
  await expect(page.getByRole('heading', { name: 'Models', exact: true })).toBeVisible()
  await shot(page, '05-models-unbound')
  const groups = await page.locator('[data-testid^="group-"]').evaluateAll((elements) =>
    elements.map((element) => ({
      id: (element.getAttribute('data-testid') ?? '').replace('group-', ''),
      positions: element.querySelectorAll('li[data-testid^="slot-"]').length,
    })),
  )
  for (const [index, group] of groups.entries()) {
    const vision = group.id === 'vision'
    const firstSource = group.id.startsWith('free') ? 'Local vLLM' : 'Lab gateway'
    await bind(
      page,
      `${group.id}.0`,
      { source: firstSource, model: `mock/${group.id}`, vision },
      index === 2 ? '06-bind-sheet' : undefined,
    )
    if (group.positions > 1) {
      const failover =
        group.id === 'general'
          ? { source: 'Broken gateway', model: 'mock/general-failover' }
          : { source: 'Local vLLM', model: `local/${group.id}` }
      await bind(page, `${group.id}.1`, { ...failover, vision })
    }
  }
  await expect(page.getByTestId('recipe-setup-models-ready')).toHaveText(
    /(\d+) of \1 decisions ready/,
    { timeout: 60000 },
  )
  await expect(page.getByTestId('slot-general.1').getByTestId('slot-state')).toHaveText(
    'Test call fails',
  )
  // General's failover fails its test, so the decisions that start on General
  // keep one live model each.
  const singleModel = page.getByTestId('recipe-setup-single-model-warning')
  await expect(singleModel).toContainText('one live model and no fallback')
  await singleModel.scrollIntoViewIfNeeded()
  await shot(page, '07-models-single-model-warning')
  await page.getByTestId('group-general').scrollIntoViewIfNeeded()
  await shot(page, '08-models-by-level')
  await page.getByRole('radio', { name: 'By decision' }).click()
  const implement = page.getByTestId('decision-implement')
  await expect(implement).toContainText('1 model · no fallback')
  await implement.getByRole('button').click()
  await implement.scrollIntoViewIfNeeded()
  await shot(page, '09-models-by-decision')

  await page.getByRole('button', { name: 'Continue' }).click()
  await expect(page.getByRole('heading', { name: 'Try routing', exact: true })).toBeVisible()
  await page.getByLabel('Prompt to route').fill('What does the regex ^\\d{3}-\\d{4}$ match?')
  await page.getByTestId('recipe-setup-route').click()
  await expect(page.getByTestId('recipe-setup-route-result')).toBeVisible({ timeout: 60000 })
  await shot(page, '10-try-routing')

  await page.getByRole('button', { name: 'Continue' }).click()
  await expect(page.getByRole('heading', { name: 'Activate', exact: true })).toBeVisible()
  await expect(page.getByTestId('recipe-setup-readiness')).toHaveText(
    /(\d+) of \1 decisions have a live model/,
  )
  await expect(page.getByTestId('recipe-setup-single-model')).toContainText('implement')
  await expect(page.getByTestId('recipe-setup-activate')).toBeEnabled()
  await shot(page, '11-activate')
  await page.getByTestId('recipe-setup-activate').click()

  await expect(page.getByTestId('recipe-setup-connect')).toBeVisible({ timeout: 120000 })
  await expect(page.getByText('vllm-sr connect claude-code --check')).toBeVisible()
  await shot(page, '12-connect-your-agent')
})
