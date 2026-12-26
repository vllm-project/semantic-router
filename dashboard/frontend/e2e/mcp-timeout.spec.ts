import { expect, test } from '@playwright/test'

import { mockAuthenticatedAppShell } from './support/auth'

test('MCP server timeout remains explicit and must be a positive whole number', async ({
  page,
}) => {
  await mockAuthenticatedAppShell(page)
  await page.goto('/settings/integrations')

  await page.getByLabel('MCP servers').getByRole('button', { name: 'Add server' }).click()
  await page.getByLabel('Name', { exact: true }).fill('Timeout test')
  await page.getByLabel('Command', { exact: true }).fill('mcp-server')

  const timeout = page.getByLabel('Timeout', { exact: true })
  const save = page.getByRole('button', { name: 'Save', exact: true })
  const testConnection = page.getByRole('button', { name: 'Test connection', exact: true })

  await expect(timeout).toHaveValue('30000')
  await expect(save).toBeEnabled()
  await expect(testConnection).toBeEnabled()

  for (const value of ['0', '-1', '1.5', '']) {
    await timeout.fill(value)
    await expect(timeout).toHaveValue(value)
    await expect(timeout).toHaveAttribute('aria-invalid', 'true')
    await expect(
      page.getByText(/Timeout (is required|must be a positive whole number)/),
    ).toBeVisible()
    await expect(save).toBeDisabled()
    await expect(testConnection).toBeDisabled()
  }

  await timeout.fill('12345')
  await expect(timeout).not.toHaveAttribute('aria-invalid', 'true')
  await expect(save).toBeEnabled()
  await expect(testConnection).toBeEnabled()
})
