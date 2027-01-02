import { expect, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell, routeActiveConfig, test } from './support/compiler'

// Parses and compiles with the real Go DSL compiler (the e2e/support/compiler.ts fixture); the
// app shell and the Router's active config are fixtures. The fixtures do not serve the full-YAML
// deploy preview (HTTP 404), so the YAML view shows the compiler's own output.
// The route form has no rung field: each rung places a model on the ladder retention.move climbs.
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
    - name: model-c
      backend_refs:
        - name: local
          endpoint: localhost:8002
          protocol: http
recipes:
  - name: default
    signals:
      keywords:
        - name: support_terms
          operator: OR
          keywords: [help]
    decisions:
      - name: ladder_route
        description: Climb the ladder when an answer falls short.
        priority: 100
        rules:
          operator: AND
          conditions:
            - type: keyword
              name: support_terms
        modelRefs:
          - model: model-a
            use_reasoning: false
            rung: 1
          - model: model-b
            rung: 2
          - model: model-c
            use_reasoning: true
            reasoning_effort: high
            rung: 3
        retention:
          move: up
`

const openLadderRoute = async (page: Page) => {
  await mockAuthenticatedAppShell(page)
  await routeActiveConfig(page, config)
  await page.goto('/builder')
  await page.getByRole('button', { name: /^ladder_route\b/ }).click()
}

// The route's modelRefs in the compiled YAML, on one line.
const modelRefsOf = (yaml: string) =>
  yaml.slice(yaml.indexOf('modelRefs:'), yaml.indexOf('retention:')).replace(/\s+/g, ' ').trim()

// The modelRefs the compiler writes for the saved DSL, once the YAML shows the edit: the
// initial YAML has the rungs as well.
const saveAndReadModelRefs = async (page: Page, edited: string) => {
  await page.getByRole('button', { name: 'Save', exact: true }).click()
  await page.getByRole('radio', { name: 'YAML', exact: true }).click()
  const compiled = page.locator('pre').filter({ hasText: 'name: ladder_route' })
  await expect(compiled).toContainText(edited)
  return modelRefsOf((await compiled.textContent()) ?? '')
}

test('keeps each model rung when only the priority of a Builder route changes', async ({
  page,
}) => {
  await openLadderRoute(page)

  // Change only the priority so the assertion cannot pass against the initial YAML.
  await page.getByLabel('Priority').fill('150')

  expect(await saveAndReadModelRefs(page, 'priority: 150')).toBe(
    'modelRefs: - model: model-a rung: 1 use_reasoning: false ' +
      '- model: model-b rung: 2 use_reasoning: false ' +
      '- model: model-c rung: 3 use_reasoning: true reasoning_effort: high',
  )
})

test('keeps the other models their rungs when a Builder route drops one', async ({ page }) => {
  await openLadderRoute(page)

  await page.getByRole('button', { name: 'Remove model 2' }).click()
  await page.getByLabel('Priority').fill('151')

  expect(await saveAndReadModelRefs(page, 'priority: 151')).toBe(
    'modelRefs: - model: model-a rung: 1 use_reasoning: false ' +
      '- model: model-c rung: 3 use_reasoning: true reasoning_effort: high',
  )
})

test('keeps a model rung when another option of it is edited', async ({ page }) => {
  await openLadderRoute(page)

  await page.getByLabel('Model 1 weight').fill('2')

  expect(await saveAndReadModelRefs(page, 'weight: 2')).toBe(
    'modelRefs: - model: model-a weight: 2 rung: 1 use_reasoning: false ' +
      '- model: model-b rung: 2 use_reasoning: false ' +
      '- model: model-c rung: 3 use_reasoning: true reasoning_effort: high',
  )
})

// Needs a compiler that carries a MODEL reasoning_description (vllm-project/semantic-router#9011).
const describedConfig = config
  .replace(
    'use_reasoning: false\n            rung: 1',
    'use_reasoning: false\n            reasoning_description: Prefer fast, direct answers.\n            rung: 1',
  )
  .replace(
    '- model: model-b\n            rung: 2',
    `- model: model-b\n            reasoning_description: ${JSON.stringify('Say "hi"\tthen 优先 🚀 \\ done ')}\n            rung: 2`,
  )

test('keeps each model reasoning_description when only the priority of a Builder route changes', async ({
  page,
}) => {
  await mockAuthenticatedAppShell(page)
  await routeActiveConfig(page, describedConfig)
  await page.goto('/builder')
  await page.getByRole('radio', { name: 'YAML', exact: true }).click()
  const initial = page.locator('pre').filter({ hasText: 'name: ladder_route' })
  await expect(initial).toContainText('reasoning_description: Prefer fast, direct answers.')
  const before = modelRefsOf((await initial.textContent()) ?? '')

  await page.getByRole('radio', { name: 'Visual', exact: true }).click()
  await page.getByRole('button', { name: /^ladder_route\b/ }).click()
  await page.getByLabel('Priority').fill('152')

  const after = await saveAndReadModelRefs(page, 'priority: 152')
  expect(after).toContain('reasoning_description: Prefer fast, direct answers.')
  // The compiler's YAML escapes the emoji, so the whole value is compared with the YAML before the edit.
  expect(after).toContain('then 优先')
  expect(after).toBe(before)
})
