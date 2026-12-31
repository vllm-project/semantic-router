import { expect, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell, routeActiveConfig, test } from './support/compiler'

// Compares what the Builder reports with the DSL it then holds, using the production Go compiler.
// The tests do not say which blocks the Builder can find: a report only has to match the source.

const routeBody = '{\n  PRIORITY 1\n  MODEL "m"\n}\n'
const indent = (source: string) => source.replace(/^(?=.)/gm, '  ')
const decisionTree =
  'SIGNAL keyword a {\n  operator: "OR"\n  keywords: ["a"]\n}\n' +
  'DECISION_TREE t {\n  IF keyword("a") { NAME yes MODEL "m" }\n  ELSE { NAME no MODEL "m" }\n}\n'

// Valid DSL that declares a route, and the text that declares it.
const routes: [title: string, name: RegExp, declaration: string, source: string][] = [
  ['plain route', /^r\b/, 'ROUTE r', `ROUTE r ${routeBody}`],
  ['route in a recipe', /^r\b/, 'ROUTE r', `RECIPE office {\n${indent(`ROUTE r ${routeBody}`)}}\n`],
  ['indented route', /^r\b/, 'ROUTE r', indent(`ROUTE r ${routeBody}`)],
  ['escaped name', /^a\sb\b/, 'ROUTE "a', `ROUTE "a\\u00a0b" ${routeBody}`],
  [
    'comment after the recipe header',
    /^r\b/,
    'ROUTE r',
    `RECIPE office { # staff\n${indent(`ROUTE r ${routeBody}`)}}\n`,
  ],
  ['route of a decision tree', /^yes\b/, 'NAME yes', decisionTree],
  [
    'route of a decision tree in a recipe',
    /^yes\b/,
    'NAME yes',
    `RECIPE office {\n${indent(decisionTree)}}\n`,
  ],
]

const editorOf = (page: Page) => page.getByRole('textbox', { name: 'Editor content', exact: true })

const showView = async (page: Page, view: 'DSL' | 'Visual') => {
  await page.getByRole('radio', { name: view, exact: true }).click()
  await editorOf(page).waitFor({ state: view === 'DSL' ? 'visible' : 'hidden' })
}

const writeSource = async (page: Page, source: string) => {
  await showView(page, 'DSL')
  await editorOf(page).fill(source)
  await showView(page, 'Visual')
}

const readSource = async (page: Page) => {
  await showView(page, 'DSL')
  return editorOf(page).inputValue()
}

const openBuilder = async (page: Page, source: string, query = '') => {
  await mockAuthenticatedAppShell(page)
  await routeActiveConfig(page, 'version: v0.5\nrecipes: [{name: default}]\n')
  // Without Monaco the DSL view is a plain text area.
  await page.route(/\/monacoSetup[^/]*$/, (request) => request.abort())
  await page.goto(`/builder${query}`)
  await writeSource(page, source)
}

const openEntity = async (page: Page, name: RegExp) => {
  await page.getByRole('button', { name }).first().click()
  // The next change of the page's URL starts from the rendered one.
  await page.getByRole('button', { name: 'Save', exact: true }).waitFor()
}

// Clicks a button and returns the title of the notification it causes, whichever that is.
const reportOf = async (page: Page, button: 'Save' | 'Delete') => {
  const notifications = page.locator('[data-sonner-toast]')
  await notifications.evaluateAll((all) => all.forEach((one) => one.setAttribute('data-seen', '')))
  await page.getByRole('button', { name: button, exact: true }).click()
  return page.locator('[data-sonner-toast]:not([data-seen]) [data-title]').first().innerText()
}

// Keeps the Builder on the program of an earlier source, as before the compiler has read an edit.
const keepProgramOf = (page: Page, source: string) =>
  page.route('**/api/dsl/parse', (route) => route.fallback({ postData: { source } }))

// A compiler request can still be in flight when a test ends.
test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: 'ignoreErrors' })
})

for (const [title, name, declaration, source] of routes) {
  test(`shows "Saved" only for an edit that was written: ${title}`, async ({ page }) => {
    await openBuilder(page, source)
    await openEntity(page, name)
    await page.getByLabel('Priority').fill('777')

    const saidSaved = (await reportOf(page, 'Save')).startsWith('Saved ')
    const typed = await page.getByLabel('Priority').inputValue()
    const saved = await readSource(page)

    expect(saidSaved).toBe(saved.includes('PRIORITY 777'))
    // An edit that was not written changes nothing else and stays in the form.
    if (!saidSaved) expect({ typed, saved }).toEqual({ typed: '777', saved: source })
  })

  test(`shows "deleted" only for a route that is gone: ${title}`, async ({ page }) => {
    await openBuilder(page, source)
    await openEntity(page, name)

    const saidDeleted = (await reportOf(page, 'Delete')).endsWith(' deleted')
    const saved = await readSource(page)

    expect(saidDeleted).toBe(!saved.includes(declaration))
    if (!saidDeleted) expect(saved).toBe(source)
  })
}

const entities = `MODEL card {
  description: "one"
}
SIGNAL context long_prompt {
  min_tokens: "32K"
  description: "one"
}
SIGNAL domain law {
  description: "law"
}
SIGNAL domain math {
  description: "math"
}
PROJECTION partition topic {
  semantics: "exclusive"
  temperature: 0.1
  members: ["law", "math"]
  default: "law"
}
PROJECTION score effort {
  method: "weighted_sum"
  inputs: [{ type: "context", name: "long_prompt", weight: 0.1 }]
}
PROJECTION mapping band {
  source: "effort"
  method: "threshold_bands"
  outputs: [{ name: "low", lt: 0.5 }, { name: "high", gte: 0.5 }]
}
PLUGIN guide system_prompt {
  enabled: true
  system_prompt: "one"
}
`
const edits: [entity: string, name: RegExp, field: RegExp, value: string, written: string][] = [
  ['model', /^card\b/, /^Description\b/, 'two', 'description: "two"'],
  ['signal', /^long.prompt\b/i, /^Description\b/, 'two', 'description: "two"'],
  ['projection partition', /^topic\b/, /^Temperature\b/, '0.7', 'temperature: 0.7'],
  ['projection score', /^effort\b/, /^Weight\b/, '0.7', 'weight: 0.7'],
  ['projection mapping', /^band\b/, /^Less Than\b/, '0.4', 'lt: 0.4'],
  ['plugin', /^guide\b/, /^System Prompt\b/, 'two', 'system_prompt: "two"'],
]

for (const [layout, source] of [
  ['plain', entities],
  ['indented', indent(entities)],
]) {
  for (const [entity, name, field, value, written] of edits) {
    test(`shows "Saved" only for an edit that was written: ${layout} ${entity}`, async ({
      page,
    }) => {
      await openBuilder(page, source)
      await openEntity(page, name)
      await page.getByLabel(field).fill(value)

      const saidSaved = (await reportOf(page, 'Save')).startsWith('Saved ')
      const saved = await readSource(page)

      expect(saidSaved).toBe(saved.includes(written))
      if (!saidSaved) expect(saved).toBe(source)
    })
  }
}

test('shows "Saved" for a form without changes', async ({ page }) => {
  // As the Builder writes it, so that saving it again changes nothing.
  const source = 'ROUTE r {\n  PRIORITY 1\n\n  MODEL "m"\n\n}\n'
  await openBuilder(page, source)
  await openEntity(page, /^r\b/)

  expect(await reportOf(page, 'Save')).toBe('Saved r')
  expect(await readSource(page)).toBe(source)
})

test('saves a route only in its own recipe when another recipe uses the name', async ({ page }) => {
  const recipe = (name: string, priority: number) =>
    `RECIPE ${name} {\n  ROUTE r {\n    PRIORITY ${priority}\n\n    MODEL "m"\n\n  }\n}\n`
  await openBuilder(page, recipe('alpha', 1) + recipe('beta', 1), '?scope=recipe:beta')
  await openEntity(page, /^r\b/)
  await page.getByLabel('Priority').fill('777')

  expect(await reportOf(page, 'Save')).toBe('Saved r')
  expect(await readSource(page)).toBe(recipe('alpha', 1) + recipe('beta', 777))
})

test('writes each of two saves made before the first one is parsed', async ({ page }) => {
  const source = `ROUTE r ${routeBody}ROUTE other ${routeBody}`
  await openBuilder(page, source)
  await openEntity(page, /^r\b/)
  await keepProgramOf(page, source)

  for (const priority of ['2', '3']) {
    await page.getByLabel('Priority').fill(priority)
    expect(await reportOf(page, 'Save')).toBe('Saved r')
  }
  const saved = await readSource(page)
  expect(saved.match(/PRIORITY \d+/g)).toEqual(['PRIORITY 3', 'PRIORITY 1'])
  expect(saved).toContain(`ROUTE other ${routeBody}`)
})

test('reports a route that has left the source, and keeps the edit', async ({ page }) => {
  await openBuilder(page, `ROUTE r ${routeBody}`)
  await openEntity(page, /^r\b/)
  await keepProgramOf(page, `ROUTE r ${routeBody}`)
  const source = `ROUTE other ${routeBody}`
  await writeSource(page, source)
  await page.getByLabel('Priority').fill('777')

  expect(await reportOf(page, 'Save')).toBe('Could not find r in the source')
  await expect(page.getByLabel('Priority')).toHaveValue('777')
  expect(await reportOf(page, 'Delete')).toBe('Could not find r in the source')
  expect(await readSource(page)).toBe(source)
})

test('reports every failed save, and saves once the route has a block', async ({ page }) => {
  await openBuilder(page, decisionTree)
  await openEntity(page, /^yes\b/)
  await page.getByLabel('Priority').fill('777')
  for (const attempt of ['first', 'second']) {
    const saidSaved = (await reportOf(page, 'Save')).startsWith('Saved ')
    const saved = await readSource(page)
    expect(saidSaved, `${attempt} attempt`).toBe(saved.includes('PRIORITY 777'))
    await showView(page, 'Visual')
    await page.getByLabel('Priority').fill('777')
  }

  await writeSource(page, `ROUTE yes ${routeBody}`)
  await expect(page.getByRole('button', { name: /^yes\s+P1\b/ })).toBeVisible()
  await page.getByLabel('Priority').fill('777')
  expect(await reportOf(page, 'Save')).toBe('Saved yes')
  expect(await readSource(page)).toContain('ROUTE yes {\n  PRIORITY 777\n')
})

test('keeps a new route in its form when its recipe is not found', async ({ page }) => {
  await openBuilder(page, `RECIPE "a\\u00a0b" {\n${indent(`ROUTE r ${routeBody}`)}}\n`)
  await page.getByRole('button', { name: 'New decision', exact: true }).first().click()
  const name = page.getByLabel(/^Name\b/)
  await name.fill('fresh')
  await page.getByRole('button', { name: 'Create', exact: true }).click()

  const failure = page.getByText(/^Could not find recipe /)
  await expect(failure.or(page.getByRole('button', { name: /^fresh\b/ }).first())).toBeVisible()
  const reported = await failure.isVisible()
  if (reported) await expect(name).toHaveValue('fresh')
  expect(reported).toBe(!(await readSource(page)).includes('ROUTE fresh'))
})
