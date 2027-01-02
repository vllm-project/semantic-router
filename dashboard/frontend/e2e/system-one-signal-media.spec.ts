import { expect } from '@playwright/test'
import { mockAuthenticatedAppShell, routeActiveConfig, test } from './support/compiler'

const yaml = `version: v0.5
global:
  model_catalog:
    deployments:
      primary: {provider: model_runtime, artifact: vllm-sr/mobius-1-flash}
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
      systemone:
        - name: media-check
          input: {video: true}
          question:
            type: noul
            instructions: Is this relevant?
`
const config = {
  version: 'v0.5',
  providers: { models: [] },
  recipes: [
    {
      name: 'default',
      signals: {
        systemone: [
          {
            name: 'media-check',
            input: { video: true },
            question: { type: 'noul', instructions: 'Is this relevant?' },
          },
        ],
      },
    },
  ],
  global: { model_catalog: { system: { decision_model: { deployment: 'vision' } } } },
}
const tasks = {
  default_deployment: 'vision',
  tasks: [],
  bindings: [],
  deployments: [
    {
      deployment: 'vision',
      model: 'vllm-sr/vela3-fast-vision',
      native_question_types: ['noul'],
      modalities: ['text', 'image'],
      tasks: [],
      ready: true,
    },
    {
      deployment: 'video',
      model: 'vllm-sr/mobius-1-flash',
      native_question_types: ['noul'],
      modalities: ['text', 'image', 'video'],
      tasks: [],
      ready: true,
    },
  ],
}

test('both signal editors update media warnings while editing', async ({ page }) => {
  await mockAuthenticatedAppShell(page)
  await routeActiveConfig(page, yaml)
  await page.route('**/api/decision-model/tasks', (route) => route.fulfill({ json: tasks }))
  await page.route('**/api/router/config/all', (route) => route.fulfill({ json: config }))
  await page.goto('/routing/signals')
  await page.getByRole('row', { name: /media-check/ }).click()
  const sheet = page.getByRole('dialog', { name: 'media-check' })
  await expect(sheet.getByText(/does not read video input/)).toBeVisible()
  await sheet.getByRole('switch', { name: 'Video' }).click()
  await expect(sheet.getByText(/does not read video input/)).toHaveCount(0)
  await sheet.getByRole('switch', { name: 'Video' }).click()
  await expect(sheet.getByText(/does not read video input/)).toBeVisible()
  // The signal-level settings follow the nested Question and Input settings.
  await sheet
    .getByRole('button', { name: /more settings at their defaults/ })
    .last()
    .click()
  await sheet.getByLabel('Deployment', { exact: true }).fill('video')
  await expect(sheet.getByText(/does not read video input/)).toHaveCount(0)
  await sheet.getByLabel('Deployment', { exact: true }).fill('vision')
  await expect(sheet.getByText(/does not read video input/)).toBeVisible()

  await page.goto('/builder')
  await page
    .getByRole('button', { name: /^media-check\b/ })
    .first()
    .click()
  await expect(page.getByText(/does not read video input/)).toBeVisible()
  await page.getByRole('switch', { name: 'Video' }).click()
  await expect(page.getByText(/does not read video input/)).toHaveCount(0)
})
