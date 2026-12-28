import { defineConfig, devices } from '@playwright/test'

// Opt-in acceptance of `vllm-sr serve --recipe` against an already-running
// stack whose sources are mock providers. No development server or retries.
export default defineConfig({
  testDir: './e2e',
  testMatch: 'recipe-setup-live.spec.ts',
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 900000,
  expect: { timeout: 30000 },
  outputDir: process.env.RECIPE_SETUP_LIVE_OUTPUT ?? 'test-results/recipe-setup-live',
  reporter: [['line']],
  use: {
    ...devices['Desktop Chrome'],
    viewport: { width: 1440, height: 900 },
    colorScheme: 'light',
    actionTimeout: 60000,
    trace: 'off',
    screenshot: 'off',
    video:
      process.env.RECIPE_SETUP_LIVE_VIDEO === '1'
        ? { mode: 'on', size: { width: 1440, height: 900 } }
        : 'off',
  },
  projects: [{ name: 'chromium' }],
})
