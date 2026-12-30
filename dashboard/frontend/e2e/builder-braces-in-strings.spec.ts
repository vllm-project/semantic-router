import { expect, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell, test, routeActiveConfig } from './support/compiler'

// Uses the production Go compiler through its HTTP handler; only server data is a fixture.
// The decompiled DSL holds braces in strings, which do not open or close a DSL block.
const config = `version: v0.5
providers:
  models:
    - name: model-a
      backend_refs:
        - name: local
          endpoint: localhost:8000
          protocol: http
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names: [vllm-sr/speed]
    recipe: speed
recipes:
  - name: default
    signals:
      keywords:
        - name: json_requests
          description: Prompts that open a JSON object with "{"
          operator: OR
          keywords:
            - json
        - name: template_requests
          description: Prompts that close a template with "}"
          operator: OR
          keywords:
            - template
    decisions:
      - name: json_route
        description: Route JSON requests.
        priority: 100
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: json_requests
        modelRefs:
          - model: model-a
        plugins:
          - type: system_prompt
            configuration:
              enabled: true
              mode: insert
              system_prompt: Reply with one JSON object and close it with }
      - name: template_route
        description: Route template requests.
        priority: 50
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: template_requests
        modelRefs:
          - model: model-a
  - name: speed
    signals:
      keywords:
        - name: speed_terms
          description: Prompts that end a block with "}"
          operator: OR
          keywords:
            - fast
    decisions:
      - name: speed_route
        description: Route fast requests.
        priority: 10
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: speed_terms
        modelRefs:
          - model: model-a
`

const openBuilder = async (page: Page, query = '') => {
  await mockAuthenticatedAppShell(page)
  await routeActiveConfig(page, config)
  await page.goto(`/builder${query}`)
}

const fieldInput = (page: Page, label: string) => page.getByLabel(new RegExp(`^${label}\\b`))

// The YAML view compiles the working copy when it opens.
const compiledOutput = async (page: Page) => {
  await page.getByRole('radio', { name: 'YAML', exact: true }).click()
  return page.locator('pre').filter({ hasText: 'name: speed_route' })
}

// A compiler request can still be in flight when a test ends.
test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: 'ignoreErrors' })
})

test('saves a Builder route whose system prompt holds a closing brace', async ({ page }) => {
  await openBuilder(page)

  await page.getByRole('button', { name: /^json_route\b/ }).click()
  await fieldInput(page, 'Priority').fill('150')
  await page.getByRole('button', { name: 'Save', exact: true }).click()

  const compiled = await compiledOutput(page)
  await expect(compiled).toContainText('priority: 150')
  await expect(compiled).toContainText(
    'system_prompt: Reply with one JSON object and close it with }',
  )
  await expect(compiled).toContainText('name: template_route')
})

test('saves a Builder signal whose description holds an opening brace', async ({ page }) => {
  await openBuilder(page)

  await page.getByRole('button', { name: /^json_requests\b/ }).click()
  await fieldInput(page, 'Description').fill('Prompts that ask for a JSON object such as "{"')
  await page.getByRole('button', { name: 'Save', exact: true }).click()

  const compiled = await compiledOutput(page)
  await expect(compiled).toContainText('Prompts that ask for a JSON object such as "{"')
  await expect(compiled).toContainText('Prompts that close a template with "}"')
})

test('adds a Builder signal after a signal whose description holds a closing brace', async ({
  page,
}) => {
  await openBuilder(page, '?add=signal')

  await page.getByRole('combobox', { name: 'Signal type' }).click()
  await page.getByRole('option', { name: /\bcontext$/ }).click()
  await fieldInput(page, 'Name').fill('long_prompts')
  await fieldInput(page, 'Min Tokens').fill('32K')
  await page.getByRole('button', { name: 'Create', exact: true }).click()

  const compiled = await compiledOutput(page)
  await expect(compiled).toContainText('name: long_prompts')
  await expect(compiled).toContainText('Prompts that close a template with "}"')
})

test('saves a Builder signal in a recipe whose strings hold braces', async ({ page }) => {
  await openBuilder(page, '?scope=recipe:speed')

  await page.getByRole('button', { name: /^speed_terms\b/ }).click()
  await fieldInput(page, 'Description').fill('Prompts that close a block with "}"')
  await page.getByRole('button', { name: 'Save', exact: true }).click()

  const compiled = await compiledOutput(page)
  await expect(compiled).toContainText('Prompts that close a block with "}"')
  await expect(compiled).toContainText('name: speed_route')
})
