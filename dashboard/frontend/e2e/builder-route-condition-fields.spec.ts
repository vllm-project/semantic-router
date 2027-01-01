import { expect, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell, test } from './support/compiler'

// Uses the production Go compiler through its HTTP handler; only server data is a fixture.
const config = `version: v0.5
providers:
  models:
    - name: model-a
      backend_refs:
        - name: local
          endpoint: localhost:8000
          protocol: http
recipes:
  - name: default
    signals:
      keywords:
        - name: urgent
          operator: OR
          keywords: [urgent]
      systemone:
        - name: safety-score
          question:
            type: choice
            instructions: Which of these labels applies to the request?
            choices:
              - key: safe
              - key: unsafe
    decisions:
      - name: unsafe_prompts_route
        description: Route unsafe prompts to a local model.
        priority: 125
        rules:
          operator: AND
          conditions:
            - type: systemone
              name: safety-score
              label: unsafe
              predicate:
                gte: 0.5
            - type: keyword
              name: urgent
              predicate:
                gt: 0.0000001
        modelRefs:
          - model: model-a
`
const condition =
  'systemone("safety-score", label: "unsafe", predicate: {gte: 0.5}) AND keyword("urgent", predicate: {gt: 0.0000001})'

const openBuilder = async (page: Page) => {
  await mockAuthenticatedAppShell(page)
  await page.route('**/api/router/config/yaml', (route) => route.fulfill({ body: config }))
  await page.goto('/builder')
  await page.getByRole('button', { name: /^unsafe_prompts_route\b/ }).click()
}

const saveAndViewYaml = async (page: Page) => {
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await page.getByRole('radio', { name: 'YAML', exact: true }).click()
  return page.locator('pre').filter({ hasText: 'name: unsafe_prompts_route' })
}

test('keeps condition qualifiers and a small bound when a Builder route is saved', async ({ page }) => {
  await openBuilder(page)
  await expect(page.getByTestId('editor-when-expression')).toHaveText(condition)

  // Change only the priority so the assertion cannot pass against the initial YAML.
  await page.getByLabel('Priority').fill('126')
  const compiled = await saveAndViewYaml(page)
  await expect(compiled).toContainText('priority: 126')
  await expect(compiled).toContainText('label: unsafe')
  await expect(compiled).toContainText('gte: 0.5')
  await expect(compiled).toContainText('gt: 1e-07')
})

test('keeps a whole number beyond int64 compilable when a Builder route is saved', async ({
  page,
}) => {
  await openBuilder(page)
  await page.getByRole('button', { name: /Score .*1e-7, edit threshold/i }).click()
  await page.getByRole('textbox', { name: 'Lower bound value' }).fill('1.234e21')
  await page.keyboard.press('Escape')
  await expect(page.getByTestId('editor-when-expression')).toContainText(
    'keyword("urgent", predicate: {gt: 1234000000000000000000.0})',
  )
  await expect(await saveAndViewYaml(page)).toContainText('gt: 1.234e+21')
})
