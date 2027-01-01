import { expect, test, type Locator, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell } from './support/auth'

const configResponse = {
  version: 'v0.5',
  providers: {
    models: [
      {
        name: 'model-a',
        backend_refs: [{ name: 'local', endpoint: 'localhost:8000', protocol: 'http' }],
      },
    ],
  },
  recipes: [
    {
      name: 'default',
      signals: {
        domains: [
          { name: 'business', description: 'Business' },
          { name: 'tech', description: 'Tech' },
        ],
        keywords: [
          { name: 'pricing', operator: 'OR', keywords: ['pricing'], case_sensitive: false },
        ],
      },
      projections: {
        partitions: [
          {
            name: 'practice_areas',
            semantics: 'exclusive',
            members: ['business', 'tech'],
            default: 'business',
          },
        ],
      },
      decisions: [
        {
          name: 'business-route',
          description: 'Route business requests',
          priority: 1,
          rules: { operator: 'AND', conditions: [{ type: 'keyword', name: 'pricing' }] },
          modelRefs: [{ model: 'model-a' }],
        },
      ],
    },
  ],
}

type SavedConfig = {
  recipes?: Array<{ decisions?: Array<{ name: string; priority?: number; description?: string }> }>
}

async function mockConfig(page: Page) {
  await mockAuthenticatedAppShell(page)
  await page.route('**/api/router/config/all', (route) => route.fulfill({ json: configResponse }))
  const saved: SavedConfig[] = []
  await page.route('**/api/router/config/update', async (route) => {
    saved.push(route.request().postDataJSON() as SavedConfig)
    await route.fulfill({ json: {} })
  })
  return saved
}

async function discardByClosing(page: Page, sheet: Locator) {
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: 'Discard changes' }).click()
  await expect(sheet).toBeHidden()
}

test.describe('Discarding an edit from the close dialog', () => {
  test('reopens a decision from the saved config and does not save the discarded value', async ({
    page,
  }) => {
    const saved = await mockConfig(page)
    await page.goto('/routing/decisions')
    const row = page.getByRole('row', { name: /business-route/ })
    const sheet = page.getByRole('dialog', { name: 'business-route' })

    await row.click()
    await sheet.getByRole('textbox', { name: 'Priority' }).fill('99')
    await discardByClosing(page, sheet)

    await row.click()
    await expect(sheet.getByRole('textbox', { name: 'Priority' })).toHaveValue('1')
    await expect(sheet.getByRole('button', { name: 'Save and apply' })).toBeDisabled()

    await sheet.getByRole('textbox', { name: 'Description' }).fill('Route pricing requests')
    await sheet.getByRole('button', { name: 'Save and apply' }).click()
    await expect.poll(() => saved.length).toBe(1)
    const decision = saved[0].recipes?.[0]?.decisions?.find((d) => d.name === 'business-route')
    expect(decision?.priority).toBe(1)
    expect(decision?.description).toBe('Route pricing requests')
  })

  test('reopens a signal from the saved config', async ({ page }) => {
    await mockConfig(page)
    await page.goto('/routing/signals')
    const row = page.getByRole('row', { name: /pricing/ })
    const sheet = page.getByRole('dialog', { name: 'pricing' })

    await row.click()
    await sheet.getByRole('combobox', { name: 'Operator' }).click()
    await page.getByRole('option', { name: 'AND' }).click()
    await expect(sheet.getByRole('combobox', { name: 'Operator' })).toHaveText(/AND/)
    await discardByClosing(page, sheet)

    await row.click()
    await expect(sheet.getByRole('combobox', { name: 'Operator' })).toHaveText(/OR/)
    await expect(sheet.getByRole('button', { name: 'Save and apply' })).toBeDisabled()
  })

  test('reopens a projection from the saved config', async ({ page }) => {
    await mockConfig(page)
    await page.goto('/routing/projections')
    const open = page.getByRole('button', { name: 'Open practice_areas' })
    const sheet = page.getByRole('dialog', { name: 'practice_areas' })

    await open.click()
    await sheet.getByRole('radio', { name: 'tech' }).click()
    await discardByClosing(page, sheet)

    await open.click()
    await expect(sheet.getByRole('radio', { name: 'business' })).toBeChecked()
    await expect(sheet.getByRole('button', { name: 'Save and apply' })).toBeDisabled()
  })
})
