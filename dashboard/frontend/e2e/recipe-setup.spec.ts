import { expect, test, type Page, type Route } from '@playwright/test'
import { mockAuthenticatedAppShell } from './support/auth'

const selection = {
  recipe: 'coding',
  title: 'Coding',
  version: '1.0.0',
  style: 'frontier-api',
  decision_model: 'vllm-sr/d3-turbo',
  platform: 'cpu',
}

const agent = { tools: true, context_window: 131072 }
const document = {
  schema: 'vllm-sr/recipe-setup/v1',
  recipe: {
    id: 'coding',
    title: 'Coding',
    summary: 'Quick questions stay cheap; implementation goes to a general model.',
    version: '1.0.0',
    entrypoint: 'vllm-sr/coding',
    model_names: ['vllm-sr/coding', 'vllm-sr/auto'],
  },
  selection,
  styles: [
    { id: 'frontier-api', title: 'Frontier API', summary: 'Cloud models.' },
    { id: 'open-weights', title: 'Open Weights', summary: 'Open models on vLLM.' },
  ],
  groups: [
    {
      id: 'fast',
      kind: 'level',
      title: 'Fast',
      needs: agent,
      positions: [{ model: 'anthropic/claude-haiku-5.5', provider: 'anthropic' }],
    },
    {
      id: 'general',
      kind: 'level',
      title: 'General',
      needs: agent,
      positions: [
        { model: 'anthropic/claude-sonnet-5.5', provider: 'anthropic' },
        { model: 'google/gemini-4-hydrogen', provider: 'gemini' },
      ],
    },
  ],
  decisions: [
    {
      name: 'quick',
      description: 'Quick questions',
      kind: 'fresh',
      steps: [{ group: 'fast', slots: ['fast'], effort: 'low', needs: agent }],
    },
    {
      name: 'implement',
      description: 'Implementation',
      kind: 'fresh',
      steps: [{ group: 'general', slots: ['general', 'general.1'], needs: agent }],
    },
    { name: 'refuse', description: 'Blocks secrets', kind: 'blocks', steps: [] },
  ],
  harnesses: [
    {
      id: 'claude-code',
      title: 'Claude Code',
      command: 'vllm-sr connect claude-code --check',
      docs: 'https://vllm-sr.ai/docs/installation/agent-harness#claude-code-and-codex-cli',
    },
    { id: 'opencode', title: 'OpenCode', command: 'vllm-sr connect opencode --check' },
  ],
}

type Binding = {
  connection: string
  model: string
  api_format: string
  facts: Record<string, unknown>
}

/** The recipe setup API, kept in memory: a model passes its test unless its id says broken. */
function recipeSetupBackend() {
  const connections: Array<Record<string, unknown>> = []
  const bindings: Record<string, Binding> = {}
  const tests: Array<Record<string, unknown>> = []
  const readiness = () => {
    const groups = document.groups.map((group) => {
      const positions = group.positions.map((_, index) => {
        const slot = `${group.id}.${index}`
        const binding = bindings[slot]
        const tested = binding && tests.find((test) => test.model === binding.model)
        const state = !binding ? 'unbound' : !tested ? 'untested' : tested.ok ? 'live' : 'failing'
        return {
          slot,
          state,
          binding,
          detail: tested && !tested.ok ? 'Provider inference returned HTTP 401.' : undefined,
        }
      })
      return {
        id: group.id,
        positions,
        live: positions.filter((position) => position.state === 'live').length,
      }
    })
    const decisions = document.decisions.map((decision) => {
      if (decision.kind === 'blocks')
        return { name: decision.name, state: 'exempt', live: 0, needed: 0 }
      const group = decision.steps[0].group
      const count = groups.find((candidate) => candidate.id === group)?.live ?? 0
      return {
        name: decision.name,
        state: count ? 'ready' : 'needs_model',
        live: count,
        needed: 1,
        single_model: count === 1,
        reason: count ? undefined : 'needs 1 model bound to its steps',
        steps: [{ group, models: count ? ['lab/mock'] : [], skipped: !count }],
      }
    })
    const ready = decisions.filter((decision) => decision.state === 'ready').length
    const single = decisions.filter(
      (decision) => 'single_model' in decision && decision.single_model,
    )
    return {
      ready,
      total: 2,
      exempt: 1,
      can_activate: ready === 2,
      single_model: single.length,
      groups,
      decisions,
    }
  }
  const view = () => ({
    selection,
    style: 'frontier-api',
    document,
    connections,
    bindings,
    tests,
    readiness: readiness(),
  })
  const json = (route: Route, body: unknown, status = 200) =>
    route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) })

  return async (page: Page) => {
    await page.route('**/api/setup/recipe', (route) => json(route, view()))
    await page.route('**/api/setup/recipe/connections', async (route) => {
      const request = route.request().postDataJSON() as {
        name: string
        provider: string
        base_url: string
        api_key?: string
      }
      const id = request.name.toLowerCase().replace(/[^a-z0-9]+/g, '-')
      connections.push({
        id,
        name: request.name,
        provider: request.provider,
        provider_name: 'OpenAI Compatible',
        base_url: request.base_url,
        has_credential: Boolean(request.api_key),
        models: ['mock/a', 'mock/b'],
      })
      await json(route, { ...view(), connection: id, auto_bound: [] })
    })
    await page.route('**/api/setup/recipe/bind', async (route) => {
      const request = route.request().postDataJSON() as {
        slot: string
        connection: string
        model: string
        facts?: Record<string, unknown>
      }
      bindings[request.slot] = {
        connection: request.connection,
        model: request.model,
        api_format: 'chat_completions',
        facts: request.facts ?? {},
      }
      await json(route, view())
    })
    await page.route('**/api/setup/recipe/test', async (route) => {
      for (const binding of Object.values(bindings)) {
        const ok = !binding.model.includes('broken')
        tests.push({
          connection: binding.connection,
          model: binding.model,
          api_format: binding.api_format,
          ok,
          at: '',
          latency_ms: 12,
          reply: { ok, message: ok ? undefined : 'Provider inference returned HTTP 401.' },
          tools: ok ? { ok: true } : undefined,
        })
      }
      await json(route, view())
    })
    await page.route('**/api/setup/recipe/preview', (route) =>
      json(route, {
        decision: 'quick',
        description: 'Quick questions',
        kind: 'fresh',
        steps: document.decisions[0].steps,
        state: readiness().decisions[0],
        signals: [],
        why: ['systemone:role:ask'],
        latency_ms: 40,
      }),
    )
    await page.route('**/api/setup/recipe/activate', async (route) => {
      const current = readiness()
      if (!current.can_activate) {
        await json(
          route,
          {
            error: 'decisions_not_ready',
            message: `${current.ready} of 2 decisions have a live model.`,
            readiness: current,
          },
          409,
        )
        return
      }
      await json(route, {
        status: 'success',
        message: 'Coding is active: 2 decisions route to live models.',
        readiness: current,
        connect: {
          recipe: 'coding',
          title: 'Coding',
          model_names: document.recipe.model_names,
          listener_port: 8899,
          harnesses: document.harnesses,
        },
      })
    })
  }
}

async function openRecipeSetup(page: Page) {
  await mockAuthenticatedAppShell(page, {
    setupState: {
      setupMode: true,
      listenerPort: 8899,
      models: 0,
      decisions: 3,
      hasModels: false,
      hasDecisions: true,
      canActivate: false,
      recipe: selection,
    },
    settings: { readonlyMode: false, setupMode: true, platform: 'cpu', envoyUrl: '' },
  })
  await recipeSetupBackend()(page)
  await page.goto('/setup')
  await expect(page.getByTestId('recipe-setup')).toBeVisible()
}

async function addGateway(page: Page) {
  await page.getByRole('button', { name: 'Connect your sources' }).click()
  await page.getByTestId('recipe-setup-add-connection').click()
  await page.getByPlaceholder(/Search \d+ providers/).fill('OpenAI Compatible')
  await page.getByRole('option', { name: 'OpenAI Compatible', exact: true }).click()
  await page.locator('#recipe-setup-connection-name').fill('Lab gateway')
  await page.locator('#recipe-setup-connection-url').fill('https://gateway.example.com/v1')
  await page.locator('#recipe-setup-connection-key').fill('sk-fixture')
  await page.getByTestId('recipe-setup-save-connection').click()
  await expect(page.getByTestId('connection-lab-gateway')).toContainText('key stored')
}

async function bind(page: Page, slot: string, model: string) {
  await page
    .getByTestId(`slot-${slot}`)
    .getByRole('button', { name: /^(Bind|Change)$/ })
    .click()
  await page.locator('#bind-model').fill(model)
  await page.locator('#bind-context').fill('131072')
  await page.getByTestId('recipe-setup-bind').click()
}

test.describe('Recipe setup', () => {
  test('binds each level, previews routing, activates and shows how to connect', async ({
    page,
  }) => {
    await openRecipeSetup(page)
    await expect(page.getByRole('heading', { name: 'Overview', exact: true })).toBeVisible()
    await addGateway(page)
    await page.getByRole('button', { name: 'Continue' }).click()
    await bind(page, 'fast.0', 'mock/a')
    await bind(page, 'general.0', 'mock/b')
    await bind(page, 'general.1', 'mock/broken')
    await expect(page.getByTestId('recipe-setup-models-ready')).toHaveText('2 of 2 decisions ready')
    await expect(page.getByTestId('slot-general.1').getByTestId('slot-state')).toHaveText(
      'Test call fails',
    )
    await expect(page.getByTestId('recipe-setup-single-model-warning')).toContainText(
      '2 decisions have one live model and no fallback',
    )
    await page.getByRole('radio', { name: 'By decision' }).click()
    await expect(page.getByTestId('decision-implement')).toContainText('1 model · no fallback')

    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByLabel('Prompt to route').fill('What does this regex match?')
    await page.getByTestId('recipe-setup-route').click()
    await expect(page.getByTestId('recipe-setup-route-result')).toContainText('systemone:role:ask')

    await page.getByRole('button', { name: 'Continue' }).click()
    await expect(page.getByTestId('recipe-setup-readiness')).toContainText(
      '2 of 2 decisions have a live model',
    )
    await expect(page.getByText('General · second choice')).toBeVisible()
    const single = page.getByTestId('recipe-setup-single-model')
    await expect(single).toContainText('quick')
    await expect(single).toContainText('implement')
    await expect(page.getByTestId('recipe-setup-activate')).toBeEnabled()
    await page.getByTestId('recipe-setup-activate').click()

    await expect(page.getByTestId('recipe-setup-connect')).toBeVisible()
    await expect(page.getByText('vllm-sr connect claude-code --check')).toBeVisible()
    await expect(page.getByText('vllm-sr connect opencode --check')).toBeVisible()
    await expect(page.getByRole('link', { name: 'Claude Code' })).toHaveAttribute(
      'href',
      /agent-harness/,
    )
  })

  test('keeps activation back until every decision has a live model', async ({ page }) => {
    await openRecipeSetup(page)
    await addGateway(page)
    await page.getByRole('button', { name: 'Continue' }).click()
    await bind(page, 'fast.0', 'mock/a')
    await expect(page.getByTestId('recipe-setup-models-ready')).toHaveText('1 of 2 decisions ready')
    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByRole('button', { name: 'Continue' }).click()
    await expect(page.getByText('Still needs a model')).toBeVisible()
    await expect(page.getByText('implement', { exact: true })).toBeVisible()
    await expect(page.getByTestId('recipe-setup-activate')).toBeDisabled()
    await page.getByRole('button', { name: 'Fix' }).click()
    await expect(page.getByRole('heading', { name: 'Models', exact: true })).toBeVisible()
  })
})
