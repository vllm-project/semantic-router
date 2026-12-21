import { expect, test, type Locator, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell } from './support/auth'

// The Decision, Signal and Projection sheets share one footer. These cases
// pin what each sheet's footer shows and sends in view-only, create and edit.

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

const noTasks = { default_deployment: 'local', tasks: [], deployments: [], bindings: [] }

// A task the keyword signal reads, which the only deployment cannot answer.
const keywordTaskUnsupported = {
  default_deployment: 'local',
  tasks: [
    {
      id: 'keyword_match',
      title: 'Keyword matching',
      description: 'Matches request keywords.',
      stage: 'request',
      input: 'text',
      output: 'match',
      full_input: false,
      template: { state: '', questions: {} },
      consumers: [{ kind: 'signal', type: 'keyword' }],
    },
  ],
  deployments: [
    {
      deployment: 'local',
      model: 'model-a',
      ready: true,
      native_question_types: [],
      tasks: [
        {
          task_id: 'keyword_match',
          supported: false,
          reason: 'no verified capability',
          quality: 'unevaluated',
        },
      ],
    },
  ],
  bindings: [],
}
const keywordUnavailableReason =
  'Keyword matching: no verified capability. Change the task binding in System One → Decision Models.'

const viewOnlyUser = {
  id: 'user-viewer-1',
  email: 'viewer@example.com',
  name: 'Viewer User',
  role: 'viewer',
  permissions: ['config.read', 'topology.read'],
}

type SavedConfig = {
  recipes?: Array<{
    decisions?: Array<{ name: string }>
    signals?: { keywords?: Array<{ name: string; operator?: string; keywords?: string[] }> }
    projections?: { partitions?: Array<{ name: string; members?: string[]; default?: string }> }
  }>
}

async function mockConfig(
  page: Page,
  { viewOnly = false, tasks = noTasks }: { viewOnly?: boolean; tasks?: unknown } = {},
) {
  await mockAuthenticatedAppShell(page, viewOnly ? { user: viewOnlyUser } : {})
  await page.route('**/api/router/config/all', (route) => route.fulfill({ json: configResponse }))
  await page.route('**/api/decision-model/tasks', (route) => route.fulfill({ json: tasks }))
  const saved: SavedConfig[] = []
  await page.route('**/api/router/config/update', async (route) => {
    saved.push(route.request().postDataJSON() as SavedConfig)
    await route.fulfill({ json: {} })
  })
  return saved
}

// The header's icon button is also named Close; the footer's comes after it.
const footerClose = (sheet: Locator) =>
  sheet.getByRole('button', { name: 'Close', exact: true }).last()

type Editor = {
  label: string
  path: string
  name: string
  open: (page: Page) => Promise<void>
  // Changes one saved value, and expects the saved value back.
  edit: (sheet: Locator, page: Page) => Promise<void>
  expectSaved: (sheet: Locator) => Promise<void>
  // A field the editor locks when the config is view only.
  lockedField: (sheet: Locator) => Locator
}

const editors: Editor[] = [
  {
    label: 'decision',
    path: '/routing/decisions',
    name: 'business-route',
    open: (page) => page.getByRole('row', { name: /business-route/ }).click(),
    edit: (sheet) => sheet.getByRole('textbox', { name: 'Priority' }).fill('99'),
    expectSaved: (sheet) =>
      expect(sheet.getByRole('textbox', { name: 'Priority' })).toHaveValue('1'),
    lockedField: (sheet) => sheet.getByRole('textbox', { name: 'Priority' }),
  },
  {
    label: 'signal',
    path: '/routing/signals',
    name: 'pricing',
    open: (page) => page.getByRole('row', { name: /pricing/ }).click(),
    edit: async (sheet, page) => {
      await sheet.getByRole('combobox', { name: 'Operator' }).click()
      await page.getByRole('option', { name: 'AND' }).click()
      // Wait for the option list to close, so a following Escape reaches the sheet.
      await expect(sheet.getByRole('combobox', { name: 'Operator' })).toHaveText(/AND/)
    },
    expectSaved: (sheet) =>
      expect(sheet.getByRole('combobox', { name: 'Operator' })).toHaveText(/OR/),
    lockedField: (sheet) => sheet.getByRole('textbox', { name: 'Name' }),
  },
  {
    label: 'projection',
    path: '/routing/projections',
    name: 'practice_areas',
    open: (page) => page.getByRole('button', { name: 'Open practice_areas' }).click(),
    edit: (sheet) => sheet.getByRole('radio', { name: 'tech' }).click(),
    expectSaved: (sheet) => expect(sheet.getByRole('radio', { name: 'business' })).toBeChecked(),
    lockedField: (sheet) => sheet.getByRole('textbox', { name: 'Name' }),
  },
]

test.describe('A view-only editor footer', () => {
  for (const editor of editors) {
    test(`offers only Close on a ${editor.label}`, async ({ page }) => {
      const saved = await mockConfig(page, { viewOnly: true })
      await page.goto(editor.path)
      await editor.open(page)
      const sheet = page.getByRole('dialog', { name: editor.name })

      await expect(sheet.getByText('View only', { exact: true })).toBeVisible()
      await expect(editor.lockedField(sheet)).toBeDisabled()
      await expect(sheet.getByRole('button', { name: 'Save and apply' })).toHaveCount(0)
      await expect(sheet.getByRole('button', { name: 'Discard' })).toHaveCount(0)

      await footerClose(sheet).click()
      await expect(sheet).toBeHidden()
      expect(saved).toHaveLength(0)
    })
  }
})

test.describe('Discarding from the editor footer', () => {
  for (const editor of editors) {
    test(`restores a ${editor.label} and reopens it clean`, async ({ page }) => {
      const saved = await mockConfig(page)
      await page.goto(editor.path)
      await editor.open(page)
      const sheet = page.getByRole('dialog', { name: editor.name })
      const save = sheet.getByRole('button', { name: 'Save and apply' })

      await expect(
        sheet.getByText('The Router validates every change when you save.'),
      ).toBeVisible()
      await expect(footerClose(sheet)).toBeVisible()
      await expect(save).toBeDisabled()

      await editor.edit(sheet, page)
      await expect(sheet.getByText('Unsaved changes')).toBeVisible()
      await expect(save).toBeEnabled()
      await sheet.getByRole('button', { name: 'Discard', exact: true }).click()
      await editor.expectSaved(sheet)
      await expect(
        sheet.getByText('The Router validates every change when you save.'),
      ).toBeVisible()
      await expect(save).toBeDisabled()

      await editor.edit(sheet, page)
      await page.keyboard.press('Escape')
      await page.getByRole('button', { name: 'Discard changes' }).click()
      await expect(sheet).toBeHidden()

      await editor.open(page)
      await editor.expectSaved(sheet)
      await expect(save).toBeDisabled()
      expect(saved).toHaveLength(0)
    })
  }
})

test.describe('Creating from the editor footer', () => {
  test('creates a decision once its own validation passes', async ({ page }) => {
    const saved = await mockConfig(page)
    await page.goto('/routing/decisions?new=1')
    const sheet = page.getByRole('dialog')
    const create = sheet.getByRole('button', { name: 'Create decision' })

    await create.click()
    await expect(sheet.getByText('Name is required.')).toBeVisible()
    expect(saved).toHaveLength(0)

    await sheet.getByRole('textbox', { name: 'Name' }).fill('refund-route')
    await create.click()
    await expect.poll(() => saved.length).toBe(1)
    const names = saved[0].recipes?.[0]?.decisions?.map((decision) => decision.name)
    expect(names).toEqual(['business-route', 'refund-route'])
  })

  test('creates a signal once its required fields are set', async ({ page }) => {
    const saved = await mockConfig(page)
    await page.goto('/routing/signals?new=keyword')
    const sheet = page.getByRole('dialog')
    const create = sheet.getByRole('button', { name: 'Create signal' })

    await create.hover()
    await expect(page.getByRole('tooltip')).toContainText('Validate and save')

    await create.click()
    await expect(sheet.getByText('Name is required.')).toBeVisible()
    await sheet.getByRole('textbox', { name: 'Name' }).fill('refunds')
    await create.click()
    await expect(sheet.getByText('Operator is required.')).toBeVisible()
    expect(saved).toHaveLength(0)

    await sheet.getByRole('combobox', { name: 'Operator' }).click()
    await page.getByRole('option', { name: 'OR' }).click()
    await sheet.getByRole('textbox', { name: 'Keywords' }).fill('refund')
    await sheet.getByRole('textbox', { name: 'Keywords' }).press('Enter')
    await create.click()
    await expect.poll(() => saved.length).toBe(1)
    const signal = saved[0].recipes?.[0]?.signals?.keywords?.find((s) => s.name === 'refunds')
    expect(signal).toMatchObject({ operator: 'OR', keywords: ['refund'] })
  })

  test('creates a partition once its members are set', async ({ page }) => {
    const saved = await mockConfig(page)
    await page.goto('/routing/projections?new=partition')
    const sheet = page.getByRole('dialog')
    const create = sheet.getByRole('button', { name: 'Create partition' })

    await create.click()
    await expect(sheet.getByText('Name is required.')).toBeVisible()
    await sheet.getByRole('textbox', { name: 'Name' }).fill('support_tiers')
    await create.click()
    await expect(sheet.getByText('Members must include at least one signal.')).toBeVisible()
    expect(saved).toHaveLength(0)

    await sheet.getByRole('textbox', { name: 'Members' }).fill('business')
    await sheet.getByRole('textbox', { name: 'Members' }).press('Enter')
    await sheet.getByRole('textbox', { name: 'Members' }).fill('tech')
    await sheet.getByRole('textbox', { name: 'Members' }).press('Enter')
    await sheet.getByRole('radio', { name: 'tech' }).click()
    await create.click()
    await expect.poll(() => saved.length).toBe(1)
    const partition = saved[0].recipes?.[0]?.projections?.partitions?.find(
      (entry) => entry.name === 'support_tiers',
    )
    expect(partition).toMatchObject({ members: ['business', 'tech'], default: 'tech' })
  })
})

test('a signal whose task cannot be answered keeps its reason and sends nothing', async ({
  page,
}) => {
  const saved = await mockConfig(page, { tasks: keywordTaskUnsupported })
  await page.goto('/routing/signals')
  await page.getByRole('row', { name: /pricing/ }).click()
  const sheet = page.getByRole('dialog', { name: 'pricing' })
  const save = sheet.getByRole('button', { name: 'Save and apply' })

  await editors[1].edit(sheet, page)
  await save.hover()
  await expect(page.getByRole('tooltip')).toContainText(keywordUnavailableReason)

  await save.click()
  await expect(
    sheet.getByRole('status').filter({ hasText: 'The signal was not saved' }),
  ).toContainText(keywordUnavailableReason)
  expect(saved).toHaveLength(0)
})
