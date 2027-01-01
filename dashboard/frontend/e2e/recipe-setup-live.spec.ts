import { mkdirSync } from 'node:fs'
import { expect, test, type Page } from '@playwright/test'

// Opt-in acceptance of `vllm-sr serve --recipe` against a running stack whose
// source is a mock of a vLLM-SR gateway with unserved_models: route. It lists
// only its own models (vllm-sr/auto and decision models) and answers any other
// name with a model of its own. The Router's decision model is real. The walk:
// the first administrator, the Overview, the source and its listed models, the
// recommendations it doesn't serve, a test answered by another model, every
// position replaced at once with a listed model, the example prompts routed,
// activation and the connect page.
// RECIPE_SETUP_LIVE_URL is the Dashboard; RECIPE_SETUP_GATEWAY_URL the mock,
// which wants RECIPE_SETUP_GATEWAY_KEY. Every shot is taken dark and light.
const dashboard = process.env.RECIPE_SETUP_LIVE_URL ?? ''
const gatewayURL = process.env.RECIPE_SETUP_GATEWAY_URL ?? ''
const gatewayKey = process.env.RECIPE_SETUP_GATEWAY_KEY ?? ''
const answerer = process.env.RECIPE_SETUP_GATEWAY_ANSWERER ?? 'deepseek/deepseek-v4.1-flash'
const shots = process.env.RECIPE_SETUP_SHOTS ?? 'test-results/recipe-setup-live/shots'

test.skip(
  !dashboard,
  'Set RECIPE_SETUP_LIVE_URL to a Dashboard that `vllm-sr serve --recipe` started.',
)

async function shot(page: Page, name: string) {
  for (const scheme of ['dark', 'light'] as const) {
    mkdirSync(`${shots}/${scheme}`, { recursive: true })
    await page.emulateMedia({ colorScheme: scheme })
    await page.waitForTimeout(450)
    await page.screenshot({ path: `${shots}/${scheme}/${name}.png` })
  }
  await page.emulateMedia({ colorScheme: 'dark' })
}

const EXAMPLE_PROMPTS = [
  'Plan the migration of our billing service to event sourcing, step by step.',
  'What does the regex ^\\d{3}-\\d{4}$ match?',
  'Implement a Go function that parses ISO 8601 durations, with tests.',
  "That's wrong. The test still fails; try a different approach.",
]

test('a gateway that answers every name: listed models, replaced recommendations, activated', async ({
  page,
}) => {
  test.setTimeout(15 * 60 * 1000)
  await page.emulateMedia({ colorScheme: 'dark' })
  await page.goto(dashboard)

  await expect(page.locator('#bootstrap-name')).toBeVisible({ timeout: 60000 })
  await page.locator('#bootstrap-name').fill('Ada Admin')
  await page.getByRole('button', { name: 'Next' }).click()
  await page.locator('#bootstrap-email').fill('admin@example.com')
  await page.getByRole('button', { name: 'Next' }).click()
  await page.locator('#bootstrap-password').fill('e2e-Password-1234')
  await page.getByRole('button', { name: 'Create admin and continue' }).click()

  await expect(page.getByTestId('recipe-setup')).toBeVisible({ timeout: 60000 })
  await expect(page.getByRole('heading', { name: 'Overview', exact: true })).toBeVisible()
  // Open Weights first and chosen; the decision model runs on CPU; only Continue moves on.
  await expect(page.getByRole('radio')).toHaveText(['Open Weights', 'Closed Models', 'Hybrid AI'])
  await expect(page.getByRole('radio', { name: 'Open Weights' })).toBeChecked()
  await expect(page.getByTestId('recipe-setup-decision-model')).toHaveText('vela3.1-fast')
  await expect(page.getByTestId('recipe-setup-vendors').locator('img')).not.toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Try routing now' })).toHaveCount(0)
  await shot(page, '01-overview')

  await page.getByRole('button', { name: 'Continue' }).click()
  await expect(page.getByRole('heading', { name: 'Connections', exact: true })).toBeVisible()
  // The source as an OpenAI Compatible gateway, the provider the sheet starts
  // on. A wrong key is refused when the source lists its models, before any
  // test call.
  const addGateway = async (key: string, capture?: string) => {
    await page.getByTestId('recipe-setup-add-connection').click()
    const first = page.getByRole('listbox', { name: 'Providers' }).getByRole('option').first()
    await expect(first).toHaveText('OpenAI Compatible')
    await expect(first).toHaveAttribute('aria-selected', 'true')
    if (capture) await shot(page, capture)
    await page.locator('#recipe-setup-connection-name').fill('Gateway')
    await page.locator('#recipe-setup-connection-url').fill(gatewayURL)
    await page.locator('#recipe-setup-connection-key').fill(key)
    await page.getByTestId('recipe-setup-save-connection').click()
    await expect(page.getByTestId('connection-gateway')).toBeVisible()
  }
  await addGateway('sk-not-the-gateway-key', '02-add-a-source')
  await expect(page.getByTestId('connection-gateway')).toContainText(
    'The source refused to list its models (HTTP 401); check the key.',
  )
  await shot(page, '03-connections-wrong-key')
  await page.getByRole('button', { name: 'Remove Gateway' }).click()
  await expect(page.getByTestId('connection-gateway')).toHaveCount(0)
  await addGateway(gatewayKey)
  const notice = page.getByTestId('recipe-setup-connection-notice')
  await expect(notice).toContainText(/Gateway lists 12 models, none of the \d+ recommended/)

  // 1. The listed models, expandable and searchable.
  const listed = page.getByTestId('listed-models-gateway')
  await expect(listed).toContainText('12 models listed')
  await listed.getByRole('button', { name: /12 models listed/ }).click()
  await expect(listed.getByRole('list')).toContainText('vllm-sr/auto')
  await expect(listed).toContainText('decision model · no chat')
  await listed.getByRole('list').evaluate((list) => list.scrollIntoView({ block: 'end' }))
  await shot(page, '04-connections-listed-models')
  await listed.getByLabel("Search Gateway's models").fill('auto')
  await expect(listed.getByRole('listitem')).toHaveCount(1)
  await shot(page, '05-connections-search')

  // 2. The recommendations it doesn't list, and the way to replace them.
  await notice.getByRole('button', { name: 'Replace them on Models' }).click()
  await expect(page.getByRole('heading', { name: 'Models', exact: true })).toBeVisible()
  const replace = page.getByTestId('recipe-setup-replace')
  await expect(replace).toContainText('need a model your sources list')
  await expect(page.getByTestId('slot-fast.0').getByTestId('slot-state')).toHaveText(
    'Not on Gateway',
  )
  await shot(page, '06-models-not-on-this-source')

  // 3. A recommendation kept by typing its id: the test is answered by
  // another model, so it isn't live.
  const fast1 = page.getByTestId('slot-fast.1')
  await fast1.getByRole('button', { name: 'Replace' }).click()
  await page.locator('#bind-model').fill('google/gemma-4-26B-A4B-it')
  await expect(page.getByText("Gateway doesn't list this model")).toBeVisible()
  await page.locator('#bind-context').fill('262144')
  await page.getByTestId('recipe-setup-bind').click()
  await expect(fast1.getByTestId('slot-state')).toHaveText('Not on this source', { timeout: 60000 })
  await expect(fast1.getByTestId('slot-reason')).toContainText(
    `answered by ${answerer}, not google/gemma-4-26B-A4B-it`,
  )
  await fast1.scrollIntoViewIfNeeded()
  await shot(page, '07-models-answered-by-another-model')

  // 4. Batch replace: one listed model for every slot that needs one. Its
  // facts start at 256K with tools and images on; each slot is checked and
  // the model tested, and the result is summarized.
  await page.getByTestId('recipe-setup-models-ready').scrollIntoViewIfNeeded()
  await page.getByTestId('recipe-setup-replace-all').click()
  const scope = page.getByTestId('bind-scope')
  await expect(scope.getByRole('radio', { name: /Every slot that needs a model/ })).toHaveAttribute(
    'aria-checked',
    'true',
  )
  const suggestion = page
    .getByTestId('bind-suggestions')
    .getByRole('button', { name: /vllm-sr\/auto/ })
  await expect(suggestion).toContainText('the test decides')
  await suggestion.click()
  await expect(page.locator('#bind-context')).toHaveValue('262144')
  await expect(page.locator('#bind-tools')).toHaveAttribute('aria-checked', 'true')
  await expect(page.locator('#bind-vision')).toHaveAttribute('aria-checked', 'true')
  const use = page.getByTestId('recipe-setup-bind')
  await expect(use).toHaveText(/^Use it in \d+ slots and test$/)
  const slots = Number((await use.textContent())?.match(/\d+/)?.[0])
  await scope.evaluate((section) => section.scrollIntoView({ block: 'center' }))
  await shot(page, '08-bind-sheet-batch')
  await page.getByTestId('bind-facts').evaluate((facts) => facts.scrollIntoView({ block: 'end' }))
  await shot(page, '09-bind-sheet-facts')
  await use.click()
  await expect(use).toHaveCount(0)
  const batch = page.getByTestId('recipe-setup-batch-result')
  await expect(batch).toContainText(`vllm-sr/auto in ${slots} slots: ${slots} live`, {
    timeout: 120000,
  })
  await expect(page.getByTestId('recipe-setup-replace')).toHaveCount(0)
  await expect(page.getByTestId('recipe-setup-models-ready')).toHaveText(
    /(\d+) of \1 decisions ready/,
    { timeout: 60000 },
  )
  await expect(page.getByTestId('slot-fast.0').getByTestId('slot-state')).toHaveText('Live')
  await expect(page.getByTestId('slot-fast.0')).toContainText(`answered by ${answerer}`)
  await batch.scrollIntoViewIfNeeded()
  await shot(page, '10-models-batch-replaced')
  await page.getByTestId('group-vision').scrollIntoViewIfNeeded()
  await shot(page, '11-models-vision-live')

  // 5. The example prompts, routed by the real decision model: different
  // decisions for different prompts.
  await page.getByRole('button', { name: 'Continue' }).click()
  await expect(page.getByRole('heading', { name: 'Try routing', exact: true })).toBeVisible()
  const decisions: string[] = []
  for (const [index, example] of EXAMPLE_PROMPTS.entries()) {
    await page.getByRole('button', { name: example, exact: true }).click()
    await expect(page.getByLabel('Prompt to route')).toHaveValue(example)
    await expect(page.getByTestId('recipe-setup-route')).toBeEnabled({ timeout: 60000 })
    await expect(page.getByTestId('recipe-setup-route-result')).toContainText(
      'gateway/vllm-sr/auto',
    )
    await expect(page.getByTestId('recipe-setup-route-readings')).toContainText(/0\.\d\d/)
    decisions.push((await page.getByTestId('recipe-setup-route-decision').textContent()) ?? '')
    await shot(page, `12-try-routing-${index + 1}`)
  }
  expect(new Set(decisions).size).toBeGreaterThanOrEqual(3)

  // 6. Activate: the source's vllm-sr/auto takes that name, so the recipe is
  // published under its own name, said before activating.
  await page.getByRole('button', { name: 'Continue' }).click()
  await expect(page.getByRole('heading', { name: 'Activate', exact: true })).toBeVisible()
  await expect(page.getByTestId('recipe-setup-readiness')).toHaveText(
    /(\d+) of \1 decisions have a live model/,
  )
  await expect(page.getByTestId('recipe-setup-name-clash')).toContainText(
    'Published as vllm-sr/software-engineering',
  )
  // One chat model on every rung: the decisions that move keep it.
  await expect(page.getByTestId('recipe-setup-single-model')).toContainText('keep that model')
  const steps = page.getByRole('navigation', { name: 'Recipe setup steps' }).getByRole('button')
  for (const step of ['Overview', 'Connections', 'Models', 'Try routing']) {
    await expect(steps.filter({ hasText: step })).toHaveAttribute('data-state', 'complete')
  }
  await expect(page.getByTestId('recipe-setup-activate')).toBeEnabled()
  await shot(page, '13-activate')
  await page.getByTestId('recipe-setup-activate').click()

  await expect(page.getByTestId('recipe-setup-connect')).toBeVisible({ timeout: 120000 })
  await expect(page.getByText('vllm-sr connect claude-code --check')).toBeVisible()
  await expect(page.getByTestId('recipe-setup-connect')).toContainText(
    'vllm-sr/software-engineering',
  )
  await shot(page, '14-connect-your-agent')

  // 7. The Dashboard after Activate, as `vllm-sr serve` runs it by default
  // (standalone): every service up and no Envoy, and the Playground's prompt
  // answered through the Router's own listener.
  await page.getByRole('button', { name: 'Open the Dashboard' }).click()
  const services = page.getByTestId('home-services')
  await expect(services).toContainText('3 of 3 operational', { timeout: 60000 })
  await expect(services).toContainText('Routing access')
  await expect(services).not.toContainText('Envoy')
  await services.scrollIntoViewIfNeeded()
  await shot(page, '15-home-services')

  await page.goto(`${dashboard}/playground`)
  const message = page.getByRole('textbox', { name: 'Message' })
  await expect(message).toBeVisible({ timeout: 60000 })
  await message.fill('Draft a limitation-of-liability clause for a SaaS agreement')
  await page.getByRole('button', { name: 'Send message' }).click()
  await expect(page.getByTestId('chat-transcript')).toContainText('A mock answer', {
    timeout: 120000,
  })
  await expect(page.getByText('Router management mutation')).toHaveCount(0)
  await shot(page, '16-playground-answer')

  await page.goto(`${dashboard}/observe/status`)
  await expect(page.getByTestId('status-page')).toContainText('3 of 3 operational', {
    timeout: 60000,
  })
  await expect(page.getByTestId('status-services-section')).not.toContainText('Envoy')
  await shot(page, '17-status')
})
