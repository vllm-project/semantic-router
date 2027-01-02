import { expect, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell, routeActiveConfig, test } from './support/compiler'

// Uses the production Go compiler through its HTTP handler; only server data is a fixture.
// The route form has no field for a model's LoRA adapter or reasoning mode.
const config = `version: v0.5
providers:
  models:
    - name: model-a
      backend_refs:
        - name: local
          endpoint: localhost:8000
          protocol: http
      loras:
        - name: support-adapter
    - name: model-b
      reasoning:
        family: qwen3
      backend_refs:
        - name: local
          endpoint: localhost:8001
          protocol: http
recipes:
  - name: default
    signals:
      keywords:
        - name: support_terms
          operator: OR
          keywords: [help]
    decisions:
      - name: support_route
        description: Answer support questions.
        priority: 100
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: support_terms
        modelRefs:
          - model: model-a
            use_reasoning: false
            lora_name: support-adapter
          - model: model-b
            use_reasoning: true
            reasoning_mode: enabled
`

const openRoute = async (page: Page) => {
  await mockAuthenticatedAppShell(page)
  await routeActiveConfig(page, config)
  await page.goto('/builder')
  await page.getByRole('button', { name: /^support_route\b/ }).click()
}

const compiledYaml = (page: Page) => page.locator('pre').filter({ hasText: 'name: support_route' })

const modelLines = (dsl: string) => /^ {2}MODEL [\s\S]*?(?=\n\n|\n\})/m.exec(dsl)?.[0]

const previewedModels = async (page: Page) =>
  modelLines(await page.locator('pre').filter({ hasText: 'ROUTE support_route' }).innerText())

// Saves the route and returns the MODEL lines of the DSL the Builder then compiles.
const saveAndReadModels = async (page: Page, edited: string) => {
  const compiled = page.waitForRequest(
    (request) =>
      request.url().endsWith('/api/dsl/compile') &&
      (request.postDataJSON() as { source: string }).source.includes(edited),
  )
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await page.getByRole('radio', { name: 'YAML', exact: true }).click()
  return modelLines(((await compiled).postDataJSON() as { source: string }).source)
}

// A compiler request can still be in flight when a test ends.
test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: 'ignoreErrors' })
})

test('previews the model attributes a Builder route is saved with', async ({ page }) => {
  await openRoute(page)
  await page.getByLabel('Priority').fill('150')

  const expected = [
    '  MODEL "model-a" (reasoning = false, lora = "support-adapter")',
    '        "model-b" (mode = "enabled", reasoning = true)',
  ].join(',\n')
  await expect.poll(() => previewedModels(page)).toBe(expected)
  expect(await saveAndReadModels(page, 'PRIORITY 150')).toBe(expected)

  const yaml = compiledYaml(page)
  await expect(yaml).toContainText('priority: 150')
  await expect(yaml).toContainText('lora_name: support-adapter')
  await expect(yaml).toContainText('reasoning_mode: enabled')
})

test('previews a small model weight as the decimal it is saved with', async ({ page }) => {
  await openRoute(page)
  await page.getByLabel('Model 1 weight').fill('1e-7')

  const expected = [
    '  MODEL "model-a" (reasoning = false, lora = "support-adapter", weight = 0.0000001)',
    '        "model-b" (mode = "enabled", reasoning = true)',
  ].join(',\n')
  await expect.poll(() => previewedModels(page)).toBe(expected)
  expect(await saveAndReadModels(page, 'weight = ')).toBe(expected)
  await expect(compiledYaml(page)).toContainText('weight: 1e-07')
})
