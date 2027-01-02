import { expect } from '@playwright/test'

import { mockAuthenticatedAppShell, routeActiveConfig, test } from './support/compiler'

// Uses the production Go compiler through its HTTP handler; only server data is a fixture.
// The Builder writes two candidates on one line and four over several lines. The YAML view shows
// both routes, so their candidates have different descriptions.
const config = `version: v0.5
providers:
  models:
    - name: llama-8b
      backend_refs:
        - name: local
          endpoint: localhost:8000
          protocol: http
    - name: qwen3:32b
      backend_refs:
        - name: local
          endpoint: localhost:8001
          protocol: http
    - name: qwen3:latest
      backend_refs:
        - name: local
          endpoint: localhost:8002
          protocol: http
    - name: gemma3:27b
      backend_refs:
        - name: local
          endpoint: localhost:8003
          protocol: http
recipes:
  - name: default
    decisions:
      - name: pick_of_two
        priority: 100
        modelRefs:
          - model: llama-8b
          - model: qwen3:32b
        algorithm:
          type: systemone
          systemone:
            instructions: Which model should answer?
            candidates:
              llama-8b: short answers
              qwen3:32b: hard questions
      - name: pick_of_four
        priority: 90
        modelRefs:
          - model: llama-8b
          - model: qwen3:32b
          - model: qwen3:latest
          - model: gemma3:27b
        algorithm:
          type: systemone
          systemone:
            instructions: Which model should answer?
            candidates:
              llama-8b: fast
              qwen3:32b: deep
              qwen3:latest: general
              gemma3:27b: long answers
`

const routes = [
  { name: 'pick_of_two', candidates: ['llama-8b: short answers', 'qwen3:32b: hard questions'] },
  {
    name: 'pick_of_four',
    candidates: [
      'llama-8b: fast',
      'qwen3:32b: deep',
      'qwen3:latest: general',
      'gemma3:27b: long answers',
    ],
  },
]

// A compiler request can still be in flight when a test ends.
test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: 'ignoreErrors' })
})

for (const { name, candidates } of routes) {
  test(`keeps the candidate names of ${name} when a Builder route is saved`, async ({ page }) => {
    await mockAuthenticatedAppShell(page)
    await routeActiveConfig(page, config)
    await page.goto('/builder')

    await page.getByRole('button', { name: new RegExp(`^${name}\\b`) }).click()
    await page.getByLabel('Priority').fill('150')
    await page.getByRole('button', { name: 'Save', exact: true }).click()

    await page.getByRole('radio', { name: 'YAML', exact: true }).click()
    const compiled = page.locator('pre').filter({ hasText: `name: ${name}` })
    await expect(compiled).toContainText('priority: 150')
    for (const candidate of candidates) await expect(compiled).toContainText(candidate)
  })
}
