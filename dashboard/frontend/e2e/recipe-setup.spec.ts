import { expect, test, type Page, type Route } from '@playwright/test'
import { mockAuthenticatedAppShell } from './support/auth'

const selection = {
  recipe: 'coding',
  title: 'Coding',
  version: '1.0.0',
  style: 'closed-models',
  decision_model: 'vllm-sr/vela3.1-fast',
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
    { id: 'open-weights', title: 'Open Weights', summary: 'Open models on vLLM.' },
    { id: 'closed-models', title: 'Closed Models', summary: 'Cloud models.' },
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

const GATEWAY_MODELS = ['vllm-sr/auto', 'vllm-sr/d3-mini', 'vllm-sr/d3-flash']
const ANSWERER = 'deepseek/deepseek-v4.1-flash'

/**
 * The recipe setup API, kept in memory: a model passes its test unless its id says broken. With
 * gateway, the source is like a vLLM-SR gateway that routes unserved names: it lists only its own
 * models, and answers any other name with one of them.
 */
function recipeSetupBackend({ gateway = false }: { gateway?: boolean } = {}) {
  const connections: Array<Record<string, unknown>> = []
  const bindings: Record<string, Binding> = {}
  const tests: Array<Record<string, unknown>> = []
  const recommended = document.groups.flatMap((group) =>
    group.positions.map((position) => position.model),
  )
  const listed = (model: string) => !gateway || GATEWAY_MODELS.includes(model)
  const readiness = () => {
    const groups = document.groups.map((group) => {
      const positions = group.positions.map((_, index) => {
        const slot = `${group.id}.${index}`
        const binding = bindings[slot]
        const tested = binding && tests.find((test) => test.model === binding.model)
        if (binding && !listed(binding.model))
          return {
            slot,
            state: 'not_on_source',
            binding,
            listing: 'not_listed',
            answered_by: tested ? ANSWERER : undefined,
            detail: `Gateway doesn't list ${binding.model}${
              tested ? `; its test call was answered by ${ANSWERER}, not ${binding.model}` : ''
            }`,
          }
        const state = !binding ? 'unbound' : !tested ? 'untested' : tested.ok ? 'live' : 'failing'
        return {
          slot,
          state,
          binding,
          detail: tested && !tested.ok ? 'Provider inference returned HTTP 401.' : undefined,
          note:
            gateway && state === 'live'
              ? `answered by ${ANSWERER}: Gateway lists ${binding?.model} and answers it with its own model`
              : undefined,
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
    const clash = Object.values(bindings).some(
      (binding) =>
        binding.model === 'vllm-sr/auto' && tests.some((test) => test.model === binding.model),
    )
    return {
      ready,
      total: 2,
      exempt: 1,
      can_activate: ready === 2,
      single_model: single.length,
      groups,
      decisions,
      published: clash ? ['vllm-sr/coding'] : document.recipe.model_names,
      name_clashes: clash
        ? [{ name: 'vllm-sr/auto', connection: 'gateway', model: 'vllm-sr/auto' }]
        : undefined,
    }
  }
  const recommendations = () =>
    gateway && connections.length
      ? Object.fromEntries(
          document.groups.flatMap((group) =>
            group.positions.map((_, index) => [`${group.id}.${index}`, { listing: 'not_listed' }]),
          ),
        )
      : {}
  const suggestions = () =>
    gateway && connections.length
      ? Object.fromEntries(
          document.groups.map((group) => [
            group.id,
            [{ connection: 'gateway', model: 'vllm-sr/auto', fit: 'unknown' }],
          ]),
        )
      : {}
  const view = () => ({
    selection,
    style: 'closed-models',
    document,
    connections,
    bindings,
    tests,
    readiness: readiness(),
    recommendations: recommendations(),
    suggestions: suggestions(),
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
        models: gateway ? GATEWAY_MODELS : ['mock/a', 'mock/b'],
        ...(gateway
          ? {
              not_listed: [...new Set(recommended)],
              decision_models: ['vllm-sr/d3-mini', 'vllm-sr/d3-flash'],
            }
          : {}),
      })
      await json(route, { ...view(), connection: id, auto_bound: [] })
    })
    await page.route('**/api/setup/recipe/bind', async (route) => {
      const request = route.request().postDataJSON() as {
        slot?: string
        slots?: string[]
        connection: string
        model: string
        facts?: Record<string, unknown>
      }
      for (const slot of request.slots ?? [request.slot ?? '']) {
        bindings[slot] = {
          connection: request.connection,
          model: request.model,
          api_format: 'chat_completions',
          facts: request.facts ?? {},
        }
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
        signals: [
          { type: 'context', name: 'quick-context', confidence: 0, confidenceAvailable: false },
          { type: 'systemone', name: 'role:ask', confidence: 0.91, confidenceAvailable: true },
        ],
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

async function openRecipeSetup(page: Page, options: { gateway?: boolean } = {}) {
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
  await recipeSetupBackend(options)(page)
  await page.goto('/setup')
  await expect(page.getByTestId('recipe-setup')).toBeVisible()
}

async function addGateway(page: Page, name = 'Lab gateway') {
  await page.getByRole('button', { name: 'Continue' }).click()
  await page.getByTestId('recipe-setup-add-connection').click()
  // OpenAI Compatible comes first and is chosen already.
  const providers = page.getByRole('listbox', { name: 'Providers' }).getByRole('option')
  await expect(providers.first()).toHaveText('OpenAI Compatible')
  await expect(providers.first()).toHaveAttribute('aria-selected', 'true')
  await expect(page.locator('#recipe-setup-connection-name')).toHaveValue('OpenAI Compatible')
  await page.locator('#recipe-setup-connection-name').fill(name)
  await page.locator('#recipe-setup-connection-url').fill('https://gateway.example.com/v1')
  await page.locator('#recipe-setup-connection-key').fill('sk-fixture')
  await page.getByTestId('recipe-setup-save-connection').click()
  await expect(
    page.getByTestId(`connection-${name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}`),
  ).toContainText('key stored')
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
    await expect(page.getByTestId('recipe-setup-route-readings').getByRole('listitem')).toHaveText([
      'role:ask0.91',
      'context: quick-context',
    ])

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

  test('opens on an Overview with the recipe marks and only Continue, and every provider shows its mark', async ({
    page,
  }) => {
    await openRecipeSetup(page)
    await expect(page.getByRole('radio')).toHaveText(['Open Weights', 'Closed Models'])
    await expect(page.getByTestId('recipe-setup-decision-model')).toHaveText('vela3.1-fast')
    await expect(page.getByTestId('recipe-setup-vendors').locator('img')).toHaveCount(2)
    await expect(page.getByTestId('recipe-setup-ladder').getByRole('listitem')).toHaveText([
      'Fast',
      'General',
    ])
    await expect(page.getByRole('button', { name: 'Try routing now' })).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Connect your sources' })).toHaveCount(0)

    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByTestId('recipe-setup-add-connection').click()
    const providers = page.getByRole('listbox', { name: 'Providers' }).getByRole('option')
    await expect(providers.first()).toHaveText('OpenAI Compatible')
    const count = await providers.count()
    expect(count).toBeGreaterThan(20)
    for (let index = 0; index < count; index += 1) {
      await expect(providers.nth(index).locator('img')).toHaveCount(1)
    }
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

  test('a gateway that answers every name: its models listed, the rest replaced, then activated', async ({
    page,
  }) => {
    await openRecipeSetup(page, { gateway: true })
    await addGateway(page, 'Gateway')
    const notice = page.getByTestId('recipe-setup-connection-notice')
    await expect(notice).toContainText('Gateway lists 3 models, none of the 3 recommended')
    const listedModels = page.getByTestId('listed-models-gateway')
    await expect(listedModels).toContainText('3 models listed')
    await expect(listedModels).toContainText('serves 0 of 3 recommended')
    await listedModels.getByRole('button', { name: /3 models listed/ }).click()
    await expect(listedModels.getByRole('list')).toContainText('vllm-sr/auto')
    await expect(listedModels).toContainText('decision model · no chat')
    await listedModels.getByLabel("Search Gateway's models").fill('flash')
    await expect(listedModels.getByRole('listitem')).toHaveCount(1)

    await notice.getByRole('button', { name: 'Replace them on Models' }).click()
    await expect(page.getByRole('heading', { name: 'Models', exact: true })).toBeVisible()
    const replace = page.getByTestId('recipe-setup-replace')
    await expect(replace).toContainText('3 positions need a model your sources list')
    await expect(page.getByTestId('slot-fast.0').getByTestId('slot-state')).toHaveText(
      'Not on Gateway',
    )

    // Kept by hand, a recommendation the gateway doesn't list stays out, with who answered.
    await page.getByTestId('slot-general.1').getByRole('button', { name: 'Replace' }).click()
    await page.locator('#bind-model').fill('google/gemini-4-hydrogen')
    await expect(page.getByText("Gateway doesn't list this model")).toBeVisible()
    await page.locator('#bind-context').fill('131072')
    await page.getByTestId('recipe-setup-bind').click()
    const general1 = page.getByTestId('slot-general.1')
    await expect(general1.getByTestId('slot-state')).toHaveText('Not on this source')
    await expect(general1.getByTestId('slot-reason')).toContainText(
      `answered by ${ANSWERER}, not google/gemini-4-hydrogen`,
    )

    // All three at once: one model for every slot that needs one, its facts at the defaults
    // (256K, tools and images), each slot checked and the model tested, then summarized.
    await replace.getByTestId('recipe-setup-replace-all').click()
    const scope = page.getByTestId('bind-scope')
    await expect(
      scope.getByRole('radio', { name: /Every slot that needs a model/ }),
    ).toHaveAttribute('aria-checked', 'true')
    const suggestion = page.getByTestId('bind-suggestions').getByRole('button')
    await expect(suggestion).toContainText('vllm-sr/auto')
    await expect(suggestion).toContainText('the test decides')
    await suggestion.click()
    const facts = page.getByTestId('bind-facts')
    await expect(facts).toContainText('Model facts')
    await expect(page.locator('#bind-context')).toHaveValue('262144')
    await expect(page.locator('#bind-tools')).toHaveAttribute('aria-checked', 'true')
    await expect(page.locator('#bind-vision')).toHaveAttribute('aria-checked', 'true')
    await expect(page.getByTestId('bind-scope-issues')).toHaveCount(0)
    await expect(page.getByTestId('recipe-setup-bind')).toHaveText('Use it in 3 slots and test')
    await page.getByTestId('recipe-setup-bind').click()
    const batch = page.getByTestId('recipe-setup-batch-result')
    await expect(batch).toContainText('vllm-sr/auto in 3 slots: 3 live')
    for (const slot of ['fast.0', 'general.0', 'general.1']) {
      await expect(page.getByTestId(`slot-${slot}`).getByTestId('slot-state')).toHaveText('Live')
    }
    await expect(page.getByTestId('slot-fast.0')).toContainText(`answered by ${ANSWERER}`)
    await expect(page.getByTestId('recipe-setup-replace')).toHaveCount(0)

    await page.getByRole('button', { name: 'Continue' }).click()
    await page.getByRole('button', { name: 'Continue' }).click()
    await expect(page.getByTestId('recipe-setup-name-clash')).toContainText(
      'Published as vllm-sr/coding',
    )
    const steps = page.getByRole('navigation', { name: 'Recipe setup steps' }).getByRole('button')
    for (const step of ['Overview', 'Connections', 'Models', 'Try routing']) {
      await expect(steps.filter({ hasText: step })).toHaveAttribute('data-state', 'complete')
    }
    await expect(steps.filter({ hasText: 'Activate' })).toHaveAttribute('data-state', 'current')
    await expect(page.getByTestId('recipe-setup-activate')).toBeEnabled()
  })

  test('fills the viewport with a footer that stays put', async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 1200 })
    await openRecipeSetup(page)
    const card = page.getByTestId('recipe-setup')
    const footer = page.getByTestId('recipe-setup-footer')
    const heights: number[] = []
    for (const step of ['Overview', 'Connections', 'Models', 'Try routing', 'Activate']) {
      await page
        .getByRole('navigation', { name: 'Recipe setup steps' })
        .getByRole('button', { name: new RegExp(step) })
        .click()
      const box = await card.boundingBox()
      const bar = await footer.boundingBox()
      expect(box && bar).toBeTruthy()
      heights.push(Math.round(box?.height ?? 0))
      expect(Math.round((bar?.y ?? 0) + (bar?.height ?? 0))).toBeGreaterThanOrEqual(
        Math.round((box?.y ?? 0) + (box?.height ?? 0)) - 2,
      )
    }
    expect(new Set(heights).size).toBe(1)
    expect(heights[0]).toBeGreaterThan(1200 - 200)
  })
})
