import { expect, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell, routeActiveConfig, test } from './support/compiler'

const surfaces = ['problems panel', 'code editor'] as const
type Surface = (typeof surfaces)[number]

const body = (priority: string) => `{\n  PRIORITY ${priority}\n  MODEL "m"\n}\n`
const signal = 'SIGNAL keyword urgent {\n  operator: "OR"\n  keywords: ["urgnt"]\n}\n'

// «old|new» marks the text a fix replaces. Nothing else may change.
const cases: [name: string, fix: string, marked: string][] = [
  ['priority', 'Set priority to 0', `ROUTE r ${body('«-5|0»')}`],
  ['tier', 'Set tier to 0', 'ROUTE r {\n  PRIORITY 1\n  TIER «-1|0»\n  MODEL "m"\n}\n'],
  [
    'threshold',
    'Set to 1',
    'SIGNAL keyword k {\n  operator: "OR"\n  method: "ngram"\n  keywords: ["1.5"]\n  ngram_threshold: «1.5|1»\n}\n',
  ],
  [
    'domain label',
    'Change to "math"',
    'SIGNAL domain math {\n  labels: ["physics", "«maths|math»"] # "maths"\n}\n',
  ],
  [
    'missing domain label',
    'Set labels to ["math"]',
    'SIGNAL domain maths {«|labels: ["math"] »}\n',
  ],
  [
    'missing temperature',
    'Set temperature to 0.1',
    'SIGNAL domain math {}\nPROJECTION partition p {\n  «|temperature: 0.1\n  »semantics: "softmax_exclusive"\n  members: ["math"]\n  default: "math"\n}\n',
  ],
  [
    'model',
    'Change to "qwen_big"',
    'MODEL qwen_big {}\nROUTE r {\n  PRIORITY 1\n  MODEL "«qwen_bg|qwen_big»" (reasoning = true)\n}\n',
  ],
  [
    'signal reference',
    'Change to "urgent"',
    `${signal}ROUTE r {\n  PRIORITY 1\n  WHEN NOT (keyword("urgent") AND keyword("«urgnt|urgent»"))\n  MODEL "m"\n}\n`,
  ],
  [
    'algorithm type',
    'Change to "static"',
    'ROUTE r {\n  PRIORITY 1\n  MODEL "m"\n  ALGORITHM «statc|static» {}\n}\n',
  ],
  [
    'same text in a comment, a string and another recipe',
    'Set priority to 0',
    `# PRIORITY -5\nRECIPE a {\nROUTE r (description = "PRIORITY -5\n{") ${body('5')}}\nRECIPE b {\nROUTE r ${body('«-5|0» # -5')}}\n`,
  ],
  [
    'Unicode and CRLF',
    'Set priority to 0',
    `# 全角 😀\r\nROUTE "é e\u0301 😀" {\tPRIORITY «-5|0» MODEL "m" }\r\n`,
  ],
  [
    'another block is malformed',
    'Set priority to 0',
    `SIGNAL keyword "😀" {\n  broken\n}\n  ROUTE r ${body('«-5|0»')}`,
  ],
]

const before = (marked: string) => marked.replace(/«([^|]*)\|[^»]*»/g, '$1')
const after = (marked: string) => marked.replace(/«[^|]*\|([^»]*)»/g, '$1')

// The editor's own copy of the source: a text area or Monaco would show other line breaks.
const storePath = '/src/stores/dslStore.ts'
const readSource = (page: Page): Promise<string> =>
  page.evaluate(async (path) => (await import(path)).useDSLStore.getState().dslSource, storePath)
const writeSource = (page: Page, source: string) =>
  page.evaluate(
    async ([path, text]) => (await import(path)).useDSLStore.getState().setDslSource(text),
    [storePath, source],
  )

const problems = (page: Page) => page.getByRole('region', { name: 'Problems' })
const notification = (page: Page, title: string) =>
  page.locator('[data-sonner-toast]').filter({ hasText: title }).first()

async function openSource(page: Page, surface: Surface, source: string) {
  await mockAuthenticatedAppShell(page)
  await routeActiveConfig(page, 'version: v0.5\nrecipes: [{name: default}]\n')
  // Without Monaco the DSL view is a plain text area.
  if (surface === 'problems panel') {
    await page.route(/\/monacoSetup[^/]*$/, (request) => request.abort())
  }
  await page.goto('/builder?mode=dsl')
  const editor =
    surface === 'problems panel'
      ? page.getByRole('textbox', { name: 'Editor content', exact: true })
      : page.locator('.vsr-dsl-editor .monaco-editor .view-lines')
  await expect(editor).toBeVisible({ timeout: 30_000 })
  await writeSource(page, source)
  await page.getByRole('button', { name: /^Validate/ }).click()
}

/** Applies the first fix of that name where the surface offers it. */
async function applyFix(page: Page, surface: Surface, fix: string) {
  const offered = page.getByRole('button', { name: fix, exact: true })
  if (surface === 'problems panel') return problems(page).locator(offered).first().click()
  // Selecting the problem puts the cursor on its marker.
  await problems(page)
    .getByRole('listitem')
    .filter({ has: offered })
    .first()
    .getByRole('button')
    .first()
    .click()
  const action = page.locator('.action-widget').getByText(fix, { exact: true }).first()
  await expect(async () => {
    // The test browser presents itself as Windows, also on a Mac.
    await page.keyboard.press('Control+.')
    await expect(action).toBeVisible({ timeout: 2_000 })
  }).toPass({ timeout: 20_000 })
  // The menu starts on its first entry.
  await page.keyboard.press('Enter')
}

test.afterEach(async ({ page }) => {
  await page.unrouteAll({ behavior: 'ignoreErrors' })
})

test('"Set priority to 0" changes the priority and nothing else', async ({ page }) => {
  await mockAuthenticatedAppShell(page)
  await routeActiveConfig(page, 'version: v0.5\nrecipes: [{name: default}]\n')
  // Without Monaco the DSL view is a plain text area.
  await page.route(/\/monacoSetup[^/]*$/, (request) => request.abort())
  await page.goto('/builder')
  await page.getByRole('radio', { name: 'DSL', exact: true }).click()
  const editor = page.getByRole('textbox', { name: 'Editor content', exact: true })
  await editor.fill('ROUTE r {\n  PRIORITY -5\n  MODEL "m"\n}\n')
  await page.getByRole('button', { name: 'Validate', exact: true }).click()
  await page.getByRole('button', { name: 'Set priority to 0' }).click()
  await expect(editor).toHaveValue('ROUTE r {\n  PRIORITY 0\n  MODEL "m"\n}\n')
})

for (const surface of surfaces) {
  for (const [name, fix, marked] of cases) {
    test(`${surface}: ${name}`, async ({ page, compilerServer }) => {
      const errorCount = async (source: string) => {
        const response = await page.request.post(`${compilerServer}/api/dsl/validate`, {
          data: { source },
        })
        return ((await response.json()) as { errorCount: number }).errorCount
      }
      // Monaco writes uniform line breaks when it edits.
      const seen = (source: string) =>
        surface === 'code editor' ? source.replace(/\r\n/g, '\n') : source

      await openSource(page, surface, before(marked))
      await applyFix(page, surface, fix)

      await expect.poll(async () => seen(await readSource(page))).toBe(seen(after(marked)))
      await expect(problems(page).getByRole('button', { name: fix, exact: true })).toHaveCount(0)
      expect(await errorCount(after(marked))).toBe(await errorCount(before(marked)))

      if (surface === 'problems panel') {
        await notification(page, fix).getByRole('button', { name: 'Undo' }).click()
      } else {
        await page.keyboard.press('Control+z')
      }
      await expect.poll(async () => seen(await readSource(page))).toBe(seen(before(marked)))
    })
  }

  test(`${surface}: several problems, fixed one after another`, async ({ page }) => {
    const marked =
      `RECIPE a {\nROUTE r ${body('«-5|0»')}ROUTE s ${body('«-5|0»')}}\n` +
      `RECIPE b {\nSIGNAL domain math {\n  labels: ["«maths|math»", "«maths|math»"]\n}\nROUTE r ${body('«-5|0»')}}\n`
    await openSource(page, surface, before(marked))
    const fixes = problems(page).getByRole('button', {
      name: /^(Set priority to 0|Change to "math")$/,
    })
    for (let left = 5; left > 0; left--) {
      await expect(fixes).toHaveCount(left)
      await applyFix(page, surface, (await fixes.first().innerText()).trim())
    }
    await expect(fixes).toHaveCount(0)
    expect(await readSource(page)).toBe(after(marked))
  })

  test(`${surface}: the source is edited after it was validated`, async ({ page }) => {
    await openSource(page, surface, `ROUTE r ${body('-5')}`)
    await expect(problems(page).getByRole('button', { name: 'Set priority to 0' })).toBeVisible()
    await writeSource(page, `# 😀\nROUTE q ${body('5')}ROUTE r ${body('-5')}`)
    await applyFix(page, surface, 'Set priority to 0')
    await expect.poll(() => readSource(page)).toBe(`# 😀\nROUTE q ${body('5')}ROUTE r ${body('0')}`)
  })
}

test('a fix of an earlier source changes nothing and says so', async ({ page }) => {
  await openSource(page, 'problems panel', `MODEL m {}\nROUTE r ${body('-5')}`)
  const fix = problems(page).getByRole('button', { name: 'Set priority to 0' })
  await expect(fix).toBeVisible()
  // A form's edit keeps the problems on screen until the compiler has read the new source.
  await page.route('**/api/dsl/parse', () => undefined)
  await page.evaluate(
    async (path) =>
      (await import(path)).useDSLStore.getState().mutateModel('m', { modality: 'ar' }),
    storePath,
  )
  const edited = await readSource(page)
  expect(edited).toContain('modality')

  await fix.click()
  await expect(notification(page, 'The fix was not applied')).toBeVisible()
  await expect(notification(page, 'Set priority to 0')).toHaveCount(0)
  expect(await readSource(page)).toBe(edited)
})

test('a fix without a target is shown as advice', async ({ page }) => {
  const source = 'SIGNAL domain math {}\nSIGNAL domain science {\n  labels: ["math"]\n}\n'
  const advice = 'Remove "math" from domain("science") or domain("math")'
  await openSource(page, 'problems panel', source)
  await expect(problems(page).getByText(advice)).toBeVisible()
  await expect(problems(page).getByRole('button', { name: advice })).toHaveCount(0)
})
