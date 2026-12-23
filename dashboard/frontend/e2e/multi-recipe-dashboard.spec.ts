import { expect, test, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell } from './support/auth'

const recipeScope = (page: Page) => page.getByRole('combobox', { name: 'Recipe', exact: true })

/** Picks a recipe from the design-system Select, whose options read "<name> <counts>". */
async function chooseRecipe(page: Page, recipe: string) {
  await recipeScope(page).click()
  // A recipe chosen before is listed under Recent as well; either option selects it.
  await page
    .getByRole('option', { name: new RegExp(`^${recipe}\\b`) })
    .first()
    .click()
}

const config = {
  version: 'v0.5',
  providers: {
    defaults: { model: 'model-a' },
    models: [{ name: 'model-a' }],
  },
  entrypoints: [
    { model_names: ['vllm-sr/balanced'], recipe: 'balanced' },
    { model_names: ['vllm-sr/private'], recipe: 'privacy' },
  ],
  recipes: [
    { name: 'default', decisions: [] },
    {
      name: 'balanced',
      description: 'Balanced objective',
      signals: {
        keywords: [
          {
            name: 'balanced-keyword',
            operator: 'OR',
            keywords: ['balanced'],
            case_sensitive: false,
          },
        ],
      },
      projections: {
        scores: [{ name: 'balanced-score', method: 'weighted_sum', inputs: [] }],
        mappings: [
          {
            name: 'balanced-map',
            source: 'balanced-score',
            method: 'threshold_bands',
            outputs: [{ name: 'balanced-standard' }],
          },
        ],
      },
      decisions: [
        {
          name: 'balanced-route',
          description: 'Balanced route',
          priority: 100,
          rules: {
            operator: 'AND',
            conditions: [{ type: 'keyword', name: 'balanced-keyword' }],
          },
          modelRefs: [{ model: 'model-a', use_reasoning: false }],
        },
      ],
    },
    {
      name: 'privacy',
      description: 'Private objective',
      projections: {
        scores: [{ name: 'private-score', method: 'weighted_sum', inputs: [] }],
        mappings: [],
      },
      signals: {
        pii: [{ name: 'private-pii', predicate: { gte: 0.8 } }],
      },
      decisions: [
        {
          name: 'private-route',
          description: 'Private route',
          priority: 100,
          rules: {
            operator: 'AND',
            conditions: [{ type: 'pii', name: 'private-pii' }],
          },
          modelRefs: [{ model: 'model-a', use_reasoning: false }],
        },
      ],
    },
  ],
}

const builtInRecipes = {
  catalog_version: 'latest',
  bundles: [
    {
      name: 'software-engineering',
      sha256: 'sha256:aaaa',
      recipes: [
        {
          name: 'software-engineering',
          description: "Route a coding agent's session by what each instruction asks for.",
          decisions: [
            {
              name: 'blocked',
              description: 'Refuse a prompt attack.',
              algorithm: null,
              minimum_candidates: 0,
            },
            {
              name: 'plan',
              description: 'Plan the work before doing it.',
              algorithm: 'static',
              minimum_candidates: 1,
            },
          ],
        },
      ],
    },
  ],
}

let savedConfig: typeof config | undefined

test.beforeEach(async ({ page }) => {
  savedConfig = undefined
  await mockAuthenticatedAppShell(page)
  await page.route('**/api/recipes/builtin', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(builtInRecipes),
    })
  })
  await page.route('**/api/router/config/all', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(config),
    })
  })
  await page.route('**/api/router/config/global', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({}),
    })
  })
  await page.route('**/api/router/config/update', async (route) => {
    savedConfig = route.request().postDataJSON() as typeof config
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ success: true }),
    })
  })
  await page.route('**/api/status', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        overall: 'healthy',
        deployment_type: 'local',
        services: [
          { name: 'router', status: 'healthy', healthy: true },
          { name: 'envoy', status: 'healthy', healthy: true },
          { name: 'dashboard', status: 'healthy', healthy: true },
        ],
        models: { models: [], summary: { loaded_models: 0, total_models: 1 } },
      }),
    })
  })
})

test('creates a public model without clipped aliases or assignments', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/routing/recipes')

  await expect(page.getByRole('tab', { name: /Public models/ })).toHaveAttribute(
    'aria-selected',
    'true',
  )
  await page.getByRole('button', { name: 'New public model', exact: true }).click()

  const dialog = page.getByRole('dialog', { name: 'New public model' })
  await expect(dialog).toBeVisible()
  await dialog.getByLabel('Model name').fill('vllm-sr/new-mixture')

  const aliasInput = dialog.getByLabel('Aliases')
  await expect(aliasInput).toHaveAttribute('placeholder', 'Add an alias')
  await aliasInput.fill('new-mixture')
  await aliasInput.press('Enter')
  await expect(dialog.getByText('new-mixture', { exact: true })).toBeVisible()

  const assignment = dialog.getByText('balanced-route', { exact: true }).first()
  const decisionTab = dialog.getByRole('tab', { name: /balanced-route/ })
  const assignmentPanel = dialog.getByRole('tabpanel', {
    name: 'balanced-route model assignment',
  })
  const aliasBox = await aliasInput.boundingBox()
  const assignmentBox = await assignment.boundingBox()
  expect(aliasBox).not.toBeNull()
  expect(assignmentBox).not.toBeNull()
  expect((aliasBox?.y ?? 0) + (aliasBox?.height ?? 0)).toBeLessThan(assignmentBox?.y ?? 0)
  expect(await dialog.evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true)
  await expect(decisionTab).toHaveAttribute('aria-selected', 'true')
  await expect(assignmentPanel).toBeVisible()
  await expect(assignmentPanel).toContainText('1 selected')

  await expect(assignmentPanel.getByRole('checkbox')).toBeChecked()
  await dialog.getByRole('button', { name: 'Create public model' }).click()
  await expect(dialog).toBeHidden()

  await expect.poll(() => savedConfig).toBeDefined()
  expect(savedConfig?.entrypoints).toContainEqual({
    model_names: ['vllm-sr/new-mixture', 'new-mixture'],
    recipe: 'balanced',
  })
  expect(savedConfig?.entrypoints).not.toContainEqual({
    model_names: ['vllm-sr/auto'],
    recipe: 'default',
  })
  const balanced = savedConfig?.recipes.find((recipe) => recipe.name === 'balanced')
  expect(balanced?.decisions[0].modelRefs).toEqual([{ model: 'model-a', use_reasoning: false }])
})

test('sends a built-in recipe to the recipe setup', async ({ page }) => {
  await page.goto('/routing/recipes')
  await page.getByRole('tab', { name: /^Recipes/ }).click()
  await page.getByRole('button', { name: 'Actions for software-engineering', exact: true }).click()
  await expect(page.getByRole('menuitem', { name: 'Create public model' })).toHaveCount(0)
  await page.getByRole('menuitem', { name: 'Set up this recipe' }).click()

  const sheet = page.getByRole('dialog')
  await expect(sheet.getByText('Set up this recipe')).toBeVisible()
  await expect(sheet.getByText('vllm-sr serve --recipe software-engineering')).toBeVisible()
  await expect(
    sheet.getByText('vllm-sr recipe export software-engineering --output config.yaml'),
  ).toBeVisible()
  await expect(sheet.getByRole('link', { name: /recipes\.vllm-sr\.ai/ })).toHaveAttribute(
    'href',
    'https://recipes.vllm-sr.ai/r/software-engineering',
  )
  await expect(sheet.getByRole('button', { name: 'Copy setup command' })).toBeVisible()
  expect(savedConfig).toBeUndefined()
})

test('dashboard and managers expose recipe-owned routing state', async ({ page }) => {
  await page.goto('/dashboard')

  await expect(page.getByTestId('home-count-decisions')).toContainText('2')
  await expect(page.getByTestId('home-count-signals')).toContainText('2')
  const routingMix = page.getByTestId('home-routing-mix')
  await expect(routingMix.getByText('balanced-route')).toBeVisible()
  await expect(routingMix.getByText('private-route')).toBeVisible()
  await expect(page.getByTestId('home-count-recipes')).toContainText('3')
  await expect(
    page.getByTestId('home-agents').getByRole('heading', { name: 'Agents in use' }),
  ).toBeVisible()

  await page.goto('/routing/signals')
  await expect(recipeScope(page)).toContainText('balanced')
  await expect(page.getByRole('row', { name: /balanced-keyword/ })).toBeVisible()
  await chooseRecipe(page, 'privacy')
  await expect(recipeScope(page)).toContainText('privacy')
  await expect(page).toHaveURL(/recipe=privacy/)
  await expect(page.getByRole('row', { name: /private-pii/ })).toBeVisible()
  await expect(page.getByRole('row', { name: /balanced-keyword/ })).toHaveCount(0)

  // A page without a recipe in its URL opens on the one chosen last in this browser.
  await page.goto('/routing/projections')
  await expect(recipeScope(page)).toContainText('privacy')
  await expect(page.getByText('private-score').first()).toBeVisible()
  await chooseRecipe(page, 'balanced')
  await expect(page.getByText('balanced-score').first()).toBeVisible()
  await expect(page.getByText('private-score')).toHaveCount(0)

  await page.goto('/routing/decisions')
  await expect(recipeScope(page)).toContainText('balanced')
  await expect(page.getByRole('row', { name: /balanced-route/ })).toBeVisible()
  await chooseRecipe(page, 'privacy')
  await expect(page.getByRole('row', { name: /private-route/ })).toBeVisible()
})

test('topology switches the complete graph and test model by entrypoint recipe', async ({
  page,
}) => {
  await page.goto('/topology')

  const scope = recipeScope(page)
  await expect(scope).toHaveText('Default routing')
  await expect(
    page.getByRole('complementary', { name: 'Topology view' }).locator('select'),
  ).toHaveCount(0)
  await expect(page.getByTestId('rf__node-decision-balanced-route')).toHaveCount(0)
  await expect(page.getByTestId('rf__node-decision-private-route')).toHaveCount(0)
  // Each option names the recipe and, below it, what the recipe routes with.
  await scope.click()
  const balanced = page.getByRole('option', { name: /^balanced\b/ })
  await expect(balanced).toContainText('1 decision · 1 signal')
  await expect(page.getByRole('option', { name: /^privacy\b/ })).toContainText(
    '1 decision · 1 signal',
  )
  await balanced.click()
  await expect(scope).toHaveText('balanced')
  await expect(page).toHaveURL(/\/routing\/topology\?scope=balanced$/)
  await expect(page.getByTestId('rf__node-decision-balanced-route')).toBeVisible()
  await expect(page.getByTestId('rf__node-signal-group-keyword')).toContainText('balanced-keyword')
  await expect(page.getByTestId('rf__node-projection-group-balanced-map')).toContainText(
    'balanced-standard',
  )

  // The Router preview tests a prompt against the recipe's public model.
  const preview = page.waitForRequest('**/api/topology/test-query')
  await page.getByRole('textbox', { name: 'Test a prompt' }).fill('balanced answers please')
  await page.getByRole('button', { name: 'Run', exact: true }).click()
  expect((await preview).postDataJSON()).toMatchObject({
    query: 'balanced answers please',
    model: 'vllm-sr/balanced',
  })

  await chooseRecipe(page, 'privacy')
  await expect(scope).toHaveText('privacy')
  await expect(page.getByTestId('rf__node-decision-private-route')).toBeVisible()
  await expect(page.getByTestId('rf__node-signal-group-pii')).toContainText('private-pii')
  await expect(page.getByTestId('rf__node-decision-balanced-route')).toHaveCount(0)
})
