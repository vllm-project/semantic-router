import { expect, test, type Page } from '@playwright/test'

import { mockAuthenticatedAppShell } from './support/auth'

const configWithPriority = (priority: number) => ({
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
          priority,
          rules: { operator: 'AND', conditions: [{ type: 'keyword', name: 'pricing' }] },
          modelRefs: [{ model: 'model-a' }],
        },
      ],
    },
  ],
})

const configWithEntrypoints = (names: string[], priority = 10) => ({
  ...configWithPriority(priority),
  entrypoints: names.map((name) => ({ model_names: [name], recipe: 'default' })),
})

const configWithSpareRecipe = () => {
  const base = configWithPriority(10)
  return {
    ...base,
    recipes: [
      ...base.recipes,
      {
        ...base.recipes[0],
        name: 'spare',
        decisions: [{ ...base.recipes[0].decisions[0], priority: 5 }],
      },
    ],
  }
}

/** Two recipes that both hold a decision named "business-route". */
const configWithRecipePair = () => {
  const base = configWithPriority(10)
  return {
    ...base,
    recipes: [
      base.recipes[0],
      {
        ...base.recipes[0],
        name: 'spare',
        decisions: [{ ...base.recipes[0].decisions[0], priority: 20 }],
      },
    ],
  }
}

/** Rename a recipe as another tab would after deleting it and creating a new one. */
const renameRecipe = (config: object, from: string, to: string) => {
  const recipes = (config as { recipes: Array<{ name: string }> }).recipes
  return {
    ...(config as Record<string, unknown>),
    recipes: recipes.map((recipe) => (recipe.name === from ? { ...recipe, name: to } : recipe)),
  }
}

type StaleSaveHarness = {
  /** The ETag of every save attempt, in order. */
  preconditions: Array<string | undefined>
  /** How many saves the server accepted. */
  accepted: () => number
  /** The priority the server would hold now. */
  serverPriority: () => number
  /** The public model names the server would hold now. */
  serverEntrypoints: () => string[]
  /** The recipe names the server would hold now. */
  serverRecipes: () => string[]
  /** The partition names a recipe on the server would hold now. */
  serverPartitions: (recipeName: string) => string[]
  /** Make the next GET return the current ETag with a body that cannot be parsed. */
  failNextReload: () => void
  /** Simulate another tab saving a newer configuration. */
  saveElsewhere: (priority: number, etag: string) => void
  /** Simulate another tab saving an arbitrary newer configuration. */
  saveElsewhereConfig: (config: object, etag: string) => void
}

type HarnessConfig = ReturnType<typeof configWithPriority> & {
  entrypoints?: Array<{ model_names: string[]; recipe: string }>
}

async function mockStaleSaveHarness(
  page: Page,
  initialConfig: HarnessConfig = configWithPriority(10),
): Promise<StaleSaveHarness> {
  await mockAuthenticatedAppShell(page)

  let server: { config: HarnessConfig; etag: string } = {
    config: initialConfig,
    etag: '"v1"',
  }
  let accepted = 0
  let failNextGet = false
  const preconditions: Array<string | undefined> = []

  await page.route('**/api/router/config/all', async (route) => {
    if (failNextGet) {
      failNextGet = false
      // The new snapshot exists (and has a new ETag), but this client cannot
      // read it. The editor must keep its old snapshot and old ETag.
      await route.fulfill({
        status: 200,
        headers: { ETag: server.etag },
        body: '{"recipes": [',
      })
      return
    }
    await route.fulfill({ json: server.config, headers: { ETag: server.etag } })
  })

  await page.route('**/api/router/config/update', async (route) => {
    const ifMatch = route.request().headers()['if-match']
    preconditions.push(ifMatch)
    if (ifMatch !== server.etag) {
      await route.fulfill({ status: 409, json: { error: 'config_conflict' } })
      return
    }
    accepted += 1
    server = { config: route.request().postDataJSON() as HarnessConfig, etag: '"v3"' }
    await route.fulfill({ json: {} })
  })

  return {
    preconditions,
    accepted: () => accepted,
    serverPriority: () => server.config.recipes[0].decisions[0].priority,
    serverEntrypoints: () =>
      (server.config.entrypoints ?? []).map((entrypoint) => entrypoint.model_names[0]),
    serverRecipes: () => server.config.recipes.map((recipe) => recipe.name),
    serverPartitions: (recipeName) => {
      const recipe = server.config.recipes.find((entry) => entry.name === recipeName)
      return (recipe?.projections?.partitions ?? []).map((partition) => partition.name)
    },
    failNextReload: () => {
      failNextGet = true
    },
    saveElsewhere: (priority, etag) => {
      server = { config: configWithPriority(priority), etag }
    },
    saveElsewhereConfig: (config, etag) => {
      server = { config: config as HarnessConfig, etag }
    },
  }
}

test('a retry after a failed 409 reload cannot overwrite the newer save', async ({ page }) => {
  const harness = await mockStaleSaveHarness(page)
  await page.goto('/routing/decisions')

  const row = page.getByRole('row', { name: /business-route/ })
  const sheet = page.getByRole('dialog', { name: 'business-route' })
  await row.click()
  const priority = sheet.getByRole('textbox', { name: 'Priority' })
  await expect(priority).toHaveValue('10')

  // The editor edits the snapshot it loaded, while another tab saves 30.
  await priority.fill('20')
  harness.saveElsewhere(30, '"v2"')
  harness.failNextReload()

  // The stale save is refused, and the reload that should bring in the newer
  // configuration fails to parse.
  await sheet.getByRole('button', { name: 'Save and apply' }).click()
  await expect(
    page.getByText(
      'The configuration changed since it was loaded. It was not overwritten; reload before saving again.',
    ),
  ).toBeVisible()
  await expect(page.getByText('The configuration could not be reloaded')).toBeVisible()
  await expect(priority).toHaveValue('20')

  // Retrying must still carry the old ETag, so the server refuses it again.
  // Carrying the ETag of the unread snapshot would overwrite the saved 30.
  await sheet.getByRole('button', { name: 'Save and apply' }).click()
  await expect.poll(() => harness.preconditions.length).toBe(2)

  expect(harness.preconditions).toEqual(['"v1"', '"v1"'])
  expect(harness.accepted()).toBe(0)
  expect(harness.serverPriority()).toBe(30)
})

test('a retry from an open Create Recipe modal cannot overwrite the newer save', async ({
  page,
}) => {
  const harness = await mockStaleSaveHarness(page)
  await page.goto('/routing/recipes')

  // The modal builds its body from the config snapshot of the render that
  // opened it, so its retry must keep that snapshot's ETag too.
  await page.getByRole('tab', { name: /Recipes/ }).click()
  await page.getByRole('button', { name: 'New recipe' }).click()
  const dialog = page.getByRole('dialog', { name: 'Create Recipe' })
  await dialog.getByRole('textbox', { name: 'Recipe name' }).fill('stale-recipe')

  harness.saveElsewhere(30, '"v2"')

  await dialog.getByRole('button', { name: 'Add' }).click()
  await expect(
    dialog.getByText(
      'The configuration changed since it was loaded. It was not overwritten; reload before saving again.',
    ),
  ).toBeVisible()

  // The reload succeeded, but this modal still holds the old draft. Retrying
  // with the newly loaded ETag would revert the saved priority to 10.
  await dialog.getByRole('button', { name: 'Add' }).click()
  await expect.poll(() => harness.preconditions.length).toBe(2)

  expect(harness.preconditions).toEqual(['"v1"', '"v1"'])
  expect(harness.accepted()).toBe(0)
  expect(harness.serverPriority()).toBe(30)
})

test('a retried public model edit keeps the ETag of the index it opened with', async ({ page }) => {
  const harness = await mockStaleSaveHarness(
    page,
    configWithEntrypoints(['alpha', 'bravo', 'charlie']),
  )
  await page.goto('/routing/recipes')

  // Let this tab load the original snapshot before another tab changes it.
  await expect(page.getByRole('button', { name: 'Actions for alpha' })).toBeVisible({
    timeout: 20000,
  })

  // Another tab removes the entry before the one this tab is editing. The
  // stored index now points at a different entry in the refreshed config.
  harness.saveElsewhereConfig(configWithEntrypoints(['bravo', 'charlie']), '"v2"')

  await page.getByRole('button', { name: 'Actions for bravo' }).click()
  await page.getByRole('menuitem', { name: 'Edit' }).click()
  const dialog = page.getByRole('dialog', { name: 'Edit public model' })
  // Rename, so the retry is not rejected by the duplicate-name check before it
  // reaches the save. The stale index is what would overwrite "charlie".
  await dialog.getByRole('textbox', { name: 'Model name' }).fill('bravo-renamed')
  await dialog.getByRole('button', { name: 'Save public model' }).click()

  // First save is refused and the reload brings in the shifted config.
  await expect(
    dialog.getByText(
      'The configuration changed since it was loaded. It was not overwritten; reload before saving again.',
    ),
  ).toBeVisible()

  // The retry still holds the old index. It must also hold the old ETag, or it
  // would overwrite "charlie" with this tab's stale entry.
  await dialog.getByRole('button', { name: 'Save public model' }).click()
  await expect.poll(() => harness.preconditions.length).toBe(2)

  expect(harness.preconditions).toEqual(['"v1"', '"v1"'])
  expect(harness.accepted()).toBe(0)
  expect(harness.serverEntrypoints()).toEqual(['bravo', 'charlie'])
})

test('a retried entrypoint delete keeps the ETag of the index it opened with', async ({ page }) => {
  const harness = await mockStaleSaveHarness(
    page,
    configWithEntrypoints(['alpha', 'bravo', 'charlie']),
  )
  await page.goto('/routing/recipes')
  await expect(page.getByRole('button', { name: 'Actions for alpha' })).toBeVisible({
    timeout: 20000,
  })

  harness.saveElsewhereConfig(configWithEntrypoints(['bravo', 'charlie']), '"v2"')

  await page.getByRole('button', { name: 'Actions for bravo' }).click()
  await page.getByRole('menuitem', { name: 'Delete' }).click()
  const dialog = page.getByRole('alertdialog', { name: 'Delete bravo?' })
  await dialog.getByRole('button', { name: 'Delete entrypoint' }).click()

  await expect(
    dialog.getByText(
      'The configuration changed since it was loaded. It was not overwritten; reload before saving again.',
    ),
  ).toBeVisible()

  // The retry would filter index 1 from the shifted config, which is now
  // "charlie". It must stay on the old ETag and be refused.
  await dialog.getByRole('button', { name: 'Delete entrypoint' }).click()
  await expect.poll(() => harness.preconditions.length).toBe(2)

  expect(harness.preconditions).toEqual(['"v1"', '"v1"'])
  expect(harness.accepted()).toBe(0)
  expect(harness.serverEntrypoints()).toEqual(['bravo', 'charlie'])
})

test('a retried recipe delete keeps the ETag of the snapshot it opened with', async ({ page }) => {
  const harness = await mockStaleSaveHarness(page, configWithSpareRecipe())
  await page.goto('/routing/recipes')

  await page.getByRole('tab', { name: /Recipes/ }).click()
  await expect(page.getByRole('button', { name: 'Actions for spare' })).toBeVisible({
    timeout: 20000,
  })
  await page.getByRole('button', { name: 'Actions for spare' }).click()
  await page.getByRole('menuitem', { name: 'Delete' }).click()
  const dialog = page.getByRole('alertdialog', { name: /Delete recipe .*spare/ })
  await dialog.getByRole('textbox').fill('spare')

  // Another tab replaces "spare" with a different recipe under the same name.
  const replacement = configWithSpareRecipe()
  replacement.recipes[1].decisions = [
    { ...replacement.recipes[1].decisions[0], name: 'spare-route-v2', priority: 40 },
  ]
  harness.saveElsewhereConfig(replacement, '"v2"')

  await dialog.getByRole('button', { name: 'Delete recipe' }).click()
  await expect(
    dialog.getByText(
      'The configuration changed since it was loaded. It was not overwritten; reload before saving again.',
    ),
  ).toBeVisible()

  // The retry still holds the old ETag. Carrying the reloaded ETag would delete
  // the replacement recipe that another tab saved under the same name.
  await dialog.getByRole('button', { name: 'Delete recipe' }).click()
  await expect.poll(() => harness.preconditions.length).toBe(2)

  expect(harness.preconditions).toEqual(['"v1"', '"v1"'])
  expect(harness.accepted()).toBe(0)
  expect(harness.serverRecipes()).toEqual(['default', 'spare'])
})

test('a recipe rename closes the open decision editor instead of retargeting it', async ({
  page,
}) => {
  const harness = await mockStaleSaveHarness(page, configWithRecipePair())
  await page.goto('/routing/decisions?recipe=spare')

  const row = page.getByRole('row', { name: /business-route/ })
  await row.click()
  const sheet = page.getByRole('dialog', { name: 'business-route' })
  const priority = sheet.getByRole('textbox', { name: 'Priority' })
  await expect(priority).toHaveValue('20')

  // Another tab renames the recipe this page edits. After the 409 reload the
  // manager falls back to "default", which holds a decision of the same name.
  harness.saveElsewhereConfig(
    renameRecipe(configWithRecipePair(), 'spare', 'spare-renamed'),
    '"v2"',
  )
  await priority.fill('30')
  await sheet.getByRole('button', { name: 'Save and apply' }).click()

  // The editor must close rather than retarget "default"'s business-route.
  await expect(sheet).toBeHidden()
  await expect(page.getByText('The recipe this page was editing changed')).toBeVisible()
  await expect(page).not.toHaveURL(/id=/)
  expect(harness.preconditions).toEqual(['"v1"'])
  expect(harness.accepted()).toBe(0)
  expect(harness.serverPriority()).toBe(10)
})

test('a recipe rename cancels a pending decision delete instead of retargeting it', async ({
  page,
}) => {
  const harness = await mockStaleSaveHarness(page, configWithRecipePair())
  await page.goto('/routing/decisions?recipe=spare')

  await page
    .getByRole('row', { name: /business-route/ })
    .getByRole('checkbox', { name: 'Select row' })
    .check()
  await page.getByRole('button', { name: 'Delete' }).click()
  const dialog = page.getByRole('alertdialog', { name: 'Delete business-route?' })
  await expect(dialog).toBeVisible()

  harness.saveElsewhereConfig(
    renameRecipe(configWithRecipePair(), 'spare', 'spare-renamed'),
    '"v2"',
  )
  await dialog.getByRole('button', { name: 'Delete decision' }).click()

  // The confirmation must close rather than offer to delete "default"'s
  // same-named decision.
  await expect(dialog).toBeHidden()
  await expect(page.getByText('The recipe this page was editing changed')).toBeVisible()
  expect(harness.preconditions).toEqual(['"v1"'])
  expect(harness.accepted()).toBe(0)
  expect(harness.serverPriority()).toBe(10)
})

test('a recipe rename cancels a pending projection delete and keeps the fallback recipe intact', async ({
  page,
}) => {
  const harness = await mockStaleSaveHarness(page, configWithRecipePair())
  await page.goto('/routing/projections?recipe=spare')

  await expect(page.getByRole('button', { name: 'Actions for practice_areas' })).toBeVisible({
    timeout: 20000,
  })
  await page.getByRole('button', { name: 'Actions for practice_areas' }).click()
  await page.getByRole('menuitem', { name: 'Delete partition' }).click()
  const dialog = page.getByRole('alertdialog', { name: 'Delete practice_areas?' })
  await expect(dialog).toBeVisible()

  // Another tab renames the recipe this page edits. After the 409 reload the
  // manager falls back to "default", which holds a partition of the same name.
  harness.saveElsewhereConfig(
    renameRecipe(configWithRecipePair(), 'spare', 'spare-renamed'),
    '"v2"',
  )
  await dialog.getByRole('button', { name: 'Delete partition' }).click()

  // The confirmation must close rather than delete "default"'s partition.
  await expect(dialog).toBeHidden()
  await expect(page.getByText('The recipe this page was editing changed')).toBeVisible()
  expect(harness.preconditions).toEqual(['"v1"'])
  expect(harness.accepted()).toBe(0)
  expect(harness.serverPartitions('default')).toEqual(['practice_areas'])
  expect(harness.serverPartitions('spare-renamed')).toEqual(['practice_areas'])

  // Reopening the delete in the renamed recipe still deletes it there.
  await page.goto('/routing/projections?recipe=spare-renamed')
  await expect(page.getByRole('button', { name: 'Actions for practice_areas' })).toBeVisible({
    timeout: 20000,
  })
  await page.getByRole('button', { name: 'Actions for practice_areas' }).click()
  await page.getByRole('menuitem', { name: 'Delete partition' }).click()
  const reopened = page.getByRole('alertdialog', { name: 'Delete practice_areas?' })
  await reopened.getByRole('button', { name: 'Delete partition' }).click()

  await expect.poll(() => harness.accepted()).toBe(1)
  expect(harness.serverPartitions('default')).toEqual(['practice_areas'])
  expect(harness.serverPartitions('spare-renamed')).toEqual([])
})
