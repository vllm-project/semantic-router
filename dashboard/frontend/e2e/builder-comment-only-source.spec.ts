import { expect, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell, routeActiveConfig, test } from './support/compiler'

// Adds the first block below a comment, using the production Go compiler through its HTTP handler.

const editorOf = (page: Page) => page.getByRole('textbox', { name: 'Editor content', exact: true })

const showView = (page: Page, view: 'DSL' | 'Visual' | 'YAML') =>
  page.getByRole('radio', { name: view, exact: true }).click()

const openBuilder = async (page: Page, source: string, query: string) => {
  await mockAuthenticatedAppShell(page)
  await routeActiveConfig(page, 'version: v0.5\nrecipes: [{name: default}]\n')
  // Without Monaco the DSL view is a plain text area.
  await page.route(/\/monacoSetup[^/]*$/, (request) => request.abort())
  await page.goto(`/builder${query}`)
  await showView(page, 'DSL')
  await editorOf(page).fill(source)
  await showView(page, 'Visual')
  await editorOf(page).waitFor({ state: 'hidden' })
}

const create = async (page: Page) => {
  const button = page.getByRole('button', { name: 'Create', exact: true })
  await button.click()
  await button.waitFor({ state: 'hidden' })
}

// A compiler request can still be in flight when a test ends.
test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: 'ignoreErrors' })
})

test('adds the first signal of a recipe below its comment', async ({ page }) => {
  await openBuilder(page, 'RECIPE office {\n  # signals\n}\n', '?scope=recipe:office&add=signal')

  await page.getByRole('combobox', { name: 'Signal type' }).click()
  await page.getByRole('option', { name: /\bcontext$/ }).click()
  await page.getByLabel(/^Name\b/).fill('long_prompts')
  await page.getByLabel(/^Min Tokens\b/).fill('32K')
  await create(page)

  await showView(page, 'DSL')
  await expect(editorOf(page)).toHaveValue(
    'RECIPE office {\n  # signals\n  SIGNAL context long_prompts {\n    min_tokens: "32K"\n  }\n}\n',
  )
  // The YAML view compiles the working copy when it opens.
  await showView(page, 'YAML')
  await expect(page.locator('pre').filter({ hasText: 'name: office' })).toContainText(
    'name: long_prompts',
  )
})

test('adds the first model below a comment that ends the source', async ({ page }) => {
  await openBuilder(page, '# models', '?add=model')

  await page.getByLabel(/^Name\b/).fill('card')
  await create(page)

  await showView(page, 'DSL')
  await expect(editorOf(page)).toHaveValue(/^# models\nMODEL card \{\n/)
})
