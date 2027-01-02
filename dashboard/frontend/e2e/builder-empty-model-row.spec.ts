import { expect, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell, routeActiveConfig, test } from './support/compiler'

// Uses the production Go compiler through its HTTP handler; only server data is a fixture.
const config = `version: v0.5
providers:
  models:
    - name: model-a
      backend_refs:
        - name: local
          endpoint: localhost:8000
          protocol: http
    - name: model-b
      backend_refs:
        - name: local
          endpoint: localhost:8001
          protocol: http
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names: [vllm-sr/office]
    recipe: office
recipes:
  - name: default
    decisions:
      - name: start_route
        priority: 100
        modelRefs:
          - model: model-a
            use_reasoning: false
  - name: office
    decisions:
      - name: office_route
        priority: 100
        modelRefs:
          - model: model-a
            use_reasoning: false
`

const openBuilder = async (page: Page, search = '') => {
  await mockAuthenticatedAppShell(page)
  await routeActiveConfig(page, config)
  // Without Monaco the DSL view is a plain text area.
  await page.route(/\/monacoSetup[^/]*$/, (request) => request.abort())
  await page.goto(`/builder${search}`)
}

const openRoute = async (page: Page, name: string, search = '') => {
  await openBuilder(page, search)
  await page.getByRole('button', { name: new RegExp(`^${name}\\b`) }).click()
  await expect(modelName(page, 1)).toHaveValue('model-a')
}

const modelName = (page: Page, row: number) => page.getByLabel(`Model ${row} name`)

// The outline before the form has a button with the same name.
const addModelRow = (page: Page) =>
  page.getByRole('button', { name: 'Add model', exact: true }).last().click()

const saveButton = (page: Page) => page.getByRole('button', { name: 'Save', exact: true })

// The MODEL statement of a route, without the indentation a recipe adds.
const modelStatement = (dsl: string, route: string) => {
  const block = dsl.slice(dsl.indexOf(`ROUTE ${route} {`))
  return /^ *MODEL [\s\S]*?(?=\n\n|\n *\})/m.exec(block.slice(0, block.search(/^ *\}/m) + 1))?.[0]
}

const lines = (statement?: string) => statement?.split('\n').map((line) => line.trim())

const previewedModels = async (page: Page, route: string) =>
  lines(
    modelStatement(
      await page
        .locator('pre')
        .filter({ hasText: `ROUTE ${route}` })
        .innerText(),
      route,
    ),
  )

const savedModels = async (page: Page, route: string) => {
  await page.getByRole('radio', { name: 'DSL', exact: true }).click()
  const editor = page.getByRole('textbox', { name: 'Editor content', exact: true })
  await expect(editor).toHaveValue(new RegExp(`ROUTE ${route} `))
  return lines(modelStatement(await editor.inputValue(), route))
}

// A compiler request can still be in flight when a test ends.
test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: 'ignoreErrors' })
})

for (const [scope, route, search] of [
  ['the default recipe', 'start_route', ''],
  ['another recipe', 'office_route', '?scope=recipe:office'],
]) {
  test(`saves the models a route of ${scope} previews, without its empty rows`, async ({
    page,
  }) => {
    await openRoute(page, route, search)
    for (let row = 2; row <= 5; row += 1) await addModelRow(page)
    await modelName(page, 3).fill('   ')
    await modelName(page, 4).fill('model-b')
    await page.getByLabel('Model 4 weight').fill('0.5')

    const expected = ['MODEL "model-a" (reasoning = false),', '"model-b" (weight = 0.5)']
    await expect.poll(() => previewedModels(page, route)).toEqual(expected)
    await saveButton(page).click()
    await expect(page.getByText(`Saved ${route}`)).toBeVisible()
    await expect(modelName(page, 2)).toHaveValue('model-b')
    await expect(modelName(page, 3)).toHaveCount(0)
    expect(await savedModels(page, route)).toEqual(expected)
  })
}

test('does not call an empty model row an unsaved change', async ({ page }) => {
  await openRoute(page, 'start_route')
  await page.getByLabel('Priority').fill('150')
  await saveButton(page).click()
  await expect(page.getByText('Matches the working copy.')).toBeVisible()

  await addModelRow(page)
  await expect(modelName(page, 2)).toBeVisible()
  await saveButton(page).click()
  await expect(page.getByText('Matches the working copy.')).toBeVisible()
  expect(await savedModels(page, 'start_route')).toEqual(['MODEL "model-a" (reasoning = false)'])
})

test('asks for the name of a model row that has settings', async ({ page }) => {
  await openRoute(page, 'start_route')
  await addModelRow(page)
  await page.getByLabel('Model 2 weight').fill('0.5')

  const problem = page.getByText('Model 2 has settings but no name.')
  await expect(problem).toBeVisible()
  await expect(saveButton(page)).toBeDisabled()

  await modelName(page, 2).fill('model-b')
  await expect(problem).toBeHidden()
  await saveButton(page).click()
  await expect(page.getByText('Saved start_route')).toBeVisible()
  expect(await savedModels(page, 'start_route')).toEqual([
    'MODEL "model-a" (reasoning = false),',
    '"model-b" (weight = 0.5)',
  ])
})

test('saves a route whose models were removed', async ({ page }) => {
  await openRoute(page, 'start_route')
  await modelName(page, 1).fill('')
  await expect(page.getByText('Model 1 has settings but no name.')).toBeVisible()
  await expect(saveButton(page)).toBeDisabled()

  await page.getByRole('button', { name: 'Remove model 1' }).click()
  await saveButton(page).click()
  await expect(page.getByText('Saved start_route')).toBeVisible()
  expect(await savedModels(page, 'start_route')).toBeUndefined()
})

test('creates a route without its empty model rows', async ({ page }) => {
  await openBuilder(page, '?add=route')
  await page.getByLabel(/^Name/).fill('new_route')
  const create = page.getByRole('button', { name: 'Create', exact: true })
  // The form starts with an empty row, and a route may have no model.
  await expect(create).toBeEnabled()

  await page.getByRole('switch', { name: 'Model 1 reasoning' }).click()
  await expect(page.getByText('Model 1 has settings but no name.')).toBeVisible()
  await expect(create).toBeDisabled()
  await modelName(page, 1).fill('model-b')
  await addModelRow(page)
  await create.click()
  expect(await savedModels(page, 'new_route')).toEqual(['MODEL "model-b" (reasoning = true)'])
})
