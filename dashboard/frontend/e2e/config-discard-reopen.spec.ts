import { expect, test, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell } from './support/auth'

const configResponse = {
  version: 'v0.5',
  listeners: [{ name: 'public', address: '0.0.0.0', port: 8801 }],
  providers: {
    defaults: { model: 'test-model' },
    models: [
      {
        name: 'test-model',
        provider_model_id: 'test-model',
        backend_refs: [{ name: 'endpoint1', endpoint: '127.0.0.1:8000', protocol: 'http' }],
      },
    ],
  },
  recipes: [
    {
      name: 'default',
      signals: {
        keywords: [
          { name: 'pricing', operator: 'OR', keywords: ['pricing'], case_sensitive: false },
        ],
      },
      decisions: [
        {
          name: 'business-route',
          priority: 1,
          description: 'Route business requests',
          rules: { type: 'jailbreak', name: 'prompt_injection' },
          modelRefs: [{ model: 'test-model' }],
        },
      ],
    },
  ],
}

type SavedConfig = {
  recipes?: Array<{
    decisions?: Array<{ name: string; priority?: number; description?: string }>
    signals?: { keywords?: Array<{ name: string; operator?: string; keywords?: string[] }> }
  }>
}

async function mockConfig(page: Page, updates: SavedConfig[]) {
  await mockAuthenticatedAppShell(page, { settings: { platform: '', readonlyMode: false } })
  await page.route('**/api/router/config/all', (route) =>
    route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(configResponse) }),
  )
  await page.route('**/api/router/config/update', async (route) => {
    updates.push(route.request().postDataJSON() as SavedConfig)
    await route.fulfill({ json: { status: 'success' } })
  })
}

test.describe('confirming discard clears the retained draft', () => {
  test('decision: a later save on another field does not submit the discarded priority', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 1000 })
    const updates: SavedConfig[] = []
    await mockConfig(page, updates)
    await page.goto('/routing/decisions')

    const row = page.getByRole('row', { name: /business-route/ })
    await row.click()
    const sheet = page.getByRole('dialog', { name: 'business-route' })

    // First edit, then close through the confirmation dialog and confirm discard.
    await sheet.getByRole('textbox', { name: 'Priority' }).fill('99')
    await expect(sheet.getByText('Unsaved changes')).toBeVisible()
    await page.keyboard.press('Escape')
    const confirm = page.getByRole('alertdialog', { name: 'Discard unsaved changes?' })
    await expect(confirm).toBeVisible()
    await confirm.getByRole('button', { name: 'Discard changes' }).click()
    await expect(sheet).toBeHidden()

    // Reopen the same decision: the discarded value must be gone.
    await row.click()
    await expect(sheet.getByRole('button', { name: 'Save and apply' })).toBeDisabled()
    await expect(sheet.getByRole('textbox', { name: 'Priority' })).toHaveValue('1')

    // Edit only the description and save.
    await sheet.getByRole('textbox', { name: 'Description' }).fill('Updated description')
    await sheet.getByRole('button', { name: 'Save and apply' }).click()

    await expect.poll(() => updates.length).toBe(1)
    const decision = updates[0].recipes?.[0]?.decisions?.find((entry) => entry.name === 'business-route')
    expect(decision?.priority).toBe(1)
    expect(decision?.description).toBe('Updated description')
  })

  test('signal: a later save on another field does not submit the discarded operator', async ({
    page,
  }) => {
    await page.setViewportSize({ width: 1440, height: 1000 })
    const updates: SavedConfig[] = []
    await mockConfig(page, updates)
    await page.goto('/routing/signals')

    const row = page.getByRole('row', { name: /pricing/ })
    await row.click()
    const sheet = page.getByRole('dialog', { name: 'pricing' })

    const operator = sheet.getByRole('combobox', { name: 'Operator' })
    await operator.click()
    await page.getByRole('option', { name: 'AND', exact: true }).click()
    await expect(operator).toHaveText('AND')
    await expect(sheet.getByText('Unsaved changes')).toBeVisible()
    await page.keyboard.press('Escape')
    const confirm = page.getByRole('alertdialog', { name: 'Discard unsaved changes?' })
    await expect(confirm).toBeVisible()
    await confirm.getByRole('button', { name: 'Discard changes' }).click()
    await expect(sheet).toBeHidden()

    await row.click()
    await expect(sheet.getByRole('button', { name: 'Save and apply' })).toBeDisabled()
    await expect(sheet.getByRole('combobox', { name: 'Operator' })).toHaveText('OR')

    await sheet.getByRole('textbox', { name: /Keyword/ }).first().fill('support')
    await sheet.getByRole('button', { name: 'Save and apply' }).click()

    await expect.poll(() => updates.length).toBe(1)
    const keyword = updates[0].recipes?.[0]?.signals?.keywords?.find((entry) => entry.name === 'pricing')
    expect(keyword?.operator).toBe('OR')
  })
})
