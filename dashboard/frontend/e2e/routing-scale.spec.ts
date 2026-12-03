import { expect, test } from '@playwright/test'

import { buildLargeRouterConfig } from '../src/testing/largeRouterConfig'
import { mockAuthenticatedAppShell } from './support/auth'

// A synthetic config at fleet scale: 640 recipes, 3,840 decisions, long names.
const config = buildLargeRouterConfig()

test.beforeEach(async ({ page }) => {
  await mockAuthenticatedAppShell(page)
  await page.route('**/api/router/config/all', (route) => route.fulfill({ json: config }))
  await page.route('**/api/router/config/global', (route) => route.fulfill({ json: config.global }))
})

test('the recipe picker searches 640 recipes, draws only the rows in view and takes the keyboard', async ({
  page,
}) => {
  await page.goto('/routing/signals')
  const trigger = page.getByRole('combobox', { name: 'Recipe', exact: true })
  await trigger.click()
  const list = page.getByRole('listbox', { name: 'Recipe' })
  await expect(list.getByRole('option').first()).toBeVisible()
  expect(await list.getByRole('option').count()).toBeLessThan(40)

  await page.keyboard.type('kepler canary')
  await expect(page.getByText(/^\d+ found$/)).toBeVisible()
  await page.keyboard.press('Enter')

  await expect(trigger).toContainText('kepler-')
  await expect(trigger).toContainText('canary')
  await expect(page).toHaveURL(/[?&]recipe=kepler-/)
})

test('a routing page opened without a recipe opens on the one chosen last', async ({ page }) => {
  await page.goto('/routing/signals')
  const trigger = page.getByRole('combobox', { name: 'Recipe', exact: true })
  await trigger.click()
  await page.keyboard.type('quartz-billing')
  await page.keyboard.press('Enter')
  await expect(trigger).toContainText('quartz-billing')
  const chosen = (await trigger.textContent())?.replace(/^Recipe/, '').trim() ?? ''

  await page.goto('/routing/decisions')
  await expect(page.getByRole('combobox', { name: 'Recipe', exact: true })).toContainText(chosen)
})

test('the recipes table and the public models grid come in pages', async ({ page }) => {
  await page.goto('/routing/recipes?tab=recipes')
  const recipesPager = page.getByRole('group', { name: 'recipes pagination' })
  await expect(recipesPager).toContainText('1–25 of 640 recipes')
  await recipesPager.getByRole('button', { name: 'Next page' }).click()
  await expect(recipesPager).toContainText('26–50 of 640 recipes')

  await page.goto('/routing/recipes')
  await expect(page.getByRole('group', { name: 'public models pagination' })).toContainText(
    '1–24 of 549 public models',
  )
})

test('Home lists the first recipes and links to all of them', async ({ page }) => {
  await page.goto('/')
  const card = page.getByRole('region', { name: 'Router intelligence' })
  await expect(card.getByText(/^First 8 of \d+ recipes$/)).toBeVisible()
  await card.getByRole('button', { name: /^View all \d+ recipes/ }).click()
  await expect(page).toHaveURL(/\/routing\/recipes\?tab=recipes$/)
})

test('Topology draws every layer and keeps every node visible across recipe switches', async ({
  page,
}) => {
  await page.goto('/routing/topology')
  await expect(page.locator('.react-flow__node').first()).toBeVisible()
  const hidden = () =>
    page.evaluate(
      () =>
        [...document.querySelectorAll('.react-flow__node')].filter(
          (node) => getComputedStyle(node).visibility === 'hidden',
        ).length,
    )
  for (const lane of ['Signals', 'Projections', 'Decisions', 'Models']) {
    await expect(page.locator('.react-flow__node-lane', { hasText: lane })).toBeVisible()
  }

  for (const query of ['quartz', 'kepler canary']) {
    await page.getByRole('combobox', { name: 'Recipe', exact: true }).click()
    await page.keyboard.type(query)
    await page.keyboard.press('Enter')
    await page.waitForTimeout(150)
    expect(await hidden()).toBe(0)
  }
})
