import { expect, test, type Request } from '@playwright/test'
import {
  dashboardSettingsResponse,
  mockAuthenticatedAppShell,
  mockAuthenticatedSession,
  TEST_CSRF_TOKEN,
} from './support/auth'

// Login and bootstrap set both cookies on the response. Only vsr_csrf is
// script-readable; the browser sends vsr_session on later same-origin requests.
const sessionResponseHeaders = (token: string) => ({
  'Content-Type': 'application/json',
  'Set-Cookie': [
    `vsr_session=${token}; Path=/; HttpOnly; SameSite=Lax`,
    `vsr_csrf=${TEST_CSRF_TOKEN}; Path=/; SameSite=Lax`,
  ].join('\n'),
})

async function hasSessionCookie(request: Request, token: string): Promise<boolean> {
  const cookie = await request.headerValue('cookie')
  return cookie?.split(';').some((part) => part.trim() === `vsr_session=${token}`) ?? false
}

const baseSetupState = {
  setupMode: false,
  listenerPort: 8700,
  models: 1,
  decisions: 1,
  hasModels: true,
  hasDecisions: true,
  canActivate: true,
}

const replayRecordWithDetailedToolTrace = {
  id: 'replay-sensitive-1',
  timestamp: '2026-04-02T10:00:00Z',
  request_id: 'req-sensitive-1',
  decision: 'business-route',
  decision_tier: 1,
  decision_priority: 210,
  original_model: 'test-model',
  selected_model: 'test-model',
  reasoning_mode: 'on',
  selection_method: 'static',
  signals: {
    domain: ['business'],
  },
  tool_trace: {
    flow: 'User Query -> Tool Calling -> Tool Execute -> LLM Answer',
    stage: 'assistant_final_response',
    tool_names: ['fetch_price'],
    steps: [
      {
        type: 'user_input',
        text: 'Confidential flow prompt 7A',
      },
      {
        type: 'assistant_tool_call',
        tool_name: 'fetch_price',
        arguments: '{"ticker":"NVDA","window":"90d"}',
      },
      {
        type: 'client_tool_result',
        tool_name: 'fetch_price',
        text: 'Confidential tool result 7B',
      },
      {
        type: 'assistant_final_response',
        text: 'Confidential final answer 7C',
      },
    ],
  },
  request_body: '{"input":"sensitive request"}',
  response_body: '{"output":"sensitive response"}',
  response_status: 200,
  from_cache: false,
  streaming: false,
}

const redactedReplayRecordWithDetailedToolTrace = {
  ...replayRecordWithDetailedToolTrace,
  request_body: '',
  response_body: '',
  tool_trace: {
    ...replayRecordWithDetailedToolTrace.tool_trace,
    steps: [
      {
        type: 'user_input',
        content_redacted: true,
      },
      {
        type: 'assistant_tool_call',
        tool_name: 'fetch_price',
        content_redacted: true,
      },
      {
        type: 'client_tool_result',
        tool_name: 'fetch_price',
        status: 'succeeded',
        content_redacted: true,
      },
      {
        type: 'assistant_final_response',
        content_redacted: true,
      },
    ],
  },
}

const SIGN_IN_HEADING = 'Welcome back'
const isHome = (url: URL) => url.pathname === '/'

test.describe('Dashboard auth flow', () => {
  test.beforeEach(async ({ page }) => {
    // Missing fixtures must never call a developer's running Dashboard.
    await page.route('**/api/**', (route) =>
      route.fulfill({
        status: 404,
        contentType: 'application/json',
        body: JSON.stringify({ error: 'Unmocked auth-flow API request' }),
      }),
    )
  })

  test('keeps the mobile sign-in form reachable', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 })
    await page.route('**/api/setup/state', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(baseSetupState),
      })
    })
    await page.route('**/api/auth/bootstrap/can-register', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ canRegister: false }),
      })
    })
    await page.route('**/api/auth/me', async (route) => {
      await route.fulfill({ status: 401, body: 'Unauthorized' })
    })

    await page.goto('/login')
    const signInButton = page.getByRole('button', { name: 'Sign in', exact: true })
    const emailInput = page.getByLabel('Email')
    const passwordInput = page.getByLabel('Password')
    await signInButton.scrollIntoViewIfNeeded()
    await expect(emailInput).toBeVisible()
    await expect(emailInput).toHaveAttribute('name', 'email')
    await expect(emailInput).toHaveAttribute('autocomplete', 'username')
    await expect(passwordInput).toBeVisible()
    await expect(passwordInput).toHaveAttribute('name', 'password')
    await expect(passwordInput).toHaveAttribute('autocomplete', 'current-password')
    await expect(signInButton).toBeVisible()
  })

  test('redirects unauthenticated protected routes to login', async ({ page }) => {
    await page.route('**/api/setup/state', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(baseSetupState),
      })
    })

    await page.route('**/api/settings', async (route) => {
      await route.fulfill({ status: 401, body: 'Unauthorized' })
    })

    await page.route('**/api/auth/bootstrap/can-register', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ canRegister: false }),
      })
    })

    await page.route('**/api/auth/me', (route) =>
      route.fulfill({ status: 401, body: 'Unauthorized' }),
    )

    await page.goto('/playground', { waitUntil: 'domcontentloaded' })

    await expect(page).toHaveURL(/\/login$/)
    await expect(page.getByRole('heading', { name: SIGN_IN_HEADING, exact: true })).toBeVisible()
    await expect(page.getByText('You’ll continue to /playground')).toBeVisible()
    await expect(page.getByRole('button', { name: /create admin/i })).toHaveCount(0)
  })

  test('login goes straight to the workspace and reuses the session for protected requests', async ({
    page,
  }) => {
    test.slow()
    const issuedToken = 'issued-dashboard-token'
    let settingsSessionObserved = false
    let statusSessionObserved = false
    const forwardedAuthorization: (string | null)[] = []

    await page.route('**/api/setup/state', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(baseSetupState),
      })
    })

    await page.route('**/api/auth/bootstrap/can-register', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ canRegister: false }),
      })
    })

    await page.route('**/api/auth/login', async (route) => {
      await route.fulfill({
        status: 200,
        headers: sessionResponseHeaders(issuedToken),
        body: JSON.stringify({
          token: issuedToken,
          user: {
            id: 'user-admin-1',
            email: 'admin@example.com',
            name: 'Admin User',
            role: 'admin',
          },
        }),
      })
    })

    await page.route('**/api/auth/me', async (route) => {
      if (!(await hasSessionCookie(route.request(), issuedToken))) {
        await route.fulfill({ status: 401, body: 'Unauthorized' })
        return
      }
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user: {
            id: 'user-admin-1',
            email: 'admin@example.com',
            name: 'Admin User',
            role: 'admin',
          },
        }),
      })
    })

    await page.route('**/api/settings', async (route) => {
      settingsSessionObserved = await hasSessionCookie(route.request(), issuedToken)
      forwardedAuthorization.push(await route.request().headerValue('authorization'))
      if (!settingsSessionObserved) {
        await route.fulfill({ status: 401, body: 'Unauthorized' })
        return
      }

      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(dashboardSettingsResponse()),
      })
    })

    await page.route('**/api/status', async (route) => {
      statusSessionObserved = await hasSessionCookie(route.request(), issuedToken)
      forwardedAuthorization.push(await route.request().headerValue('authorization'))
      if (!statusSessionObserved) {
        await route.fulfill({ status: 401, body: 'Unauthorized' })
        return
      }
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          overall: 'healthy',
          deployment_type: 'local',
          services: [],
        }),
      })
    })

    await page.route('**/api/router/config/all', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          version: 'v0.5',
          providers: { models: [] },
          recipes: [{ name: 'default' }],
        }),
      })
    })

    await page.route('**/api/mcp/servers', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify([]),
      })
    })

    await page.route('**/api/mcp/tools', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tools: [] }),
      })
    })

    await page.goto('/login')
    await page.getByPlaceholder('you@example.com').fill('admin@example.com')
    await page.getByPlaceholder('••••••••').fill('secret-password')
    await page.getByRole('button', { name: 'Sign in', exact: true }).click()
    await expect(page).toHaveURL(isHome, { timeout: 12000 })
    await expect(page.getByRole('navigation', { name: 'Primary' })).toBeVisible()
    await expect.poll(() => settingsSessionObserved).toBe(true)
    await expect.poll(() => statusSessionObserved).toBe(true)
    expect(forwardedAuthorization.every((header) => header === null)).toBe(true)
    const sessionCookie = (await page.context().cookies()).find(
      (cookie) => cookie.name === 'vsr_session',
    )
    expect(sessionCookie).toMatchObject({
      value: issuedToken,
      httpOnly: true,
      sameSite: 'Lax',
      path: '/',
    })
    const browserState = await page.evaluate(() => ({
      cookie: document.cookie,
      storedToken: localStorage.getItem('vsr_auth_token'),
    }))
    expect(browserState.cookie).toContain(`vsr_csrf=${TEST_CSRF_TOKEN}`)
    expect(browserState.cookie).not.toContain('vsr_session')
    expect(browserState.storedToken).toBeNull()

    // A new page has no in-memory token; /api/auth/me must restore the cookie session.
    await page.reload()
    await expect(page.getByRole('navigation', { name: 'Primary' })).toBeVisible()
    await expect(page).toHaveURL(isHome)
    await expect(page.getByRole('heading', { name: SIGN_IN_HEADING })).toHaveCount(0)
  })

  test('bootstrap registration continues to the setup wizard', async ({ page }) => {
    test.slow()
    const issuedToken = 'bootstrap-dashboard-token'
    let registerPayload: Record<string, unknown> | null = null
    let setupStateRequestCount = 0

    await page.route('**/api/setup/state', async (route) => {
      setupStateRequestCount += 1
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(
          setupStateRequestCount === 1
            ? baseSetupState
            : {
                ...baseSetupState,
                setupMode: true,
                models: 0,
                decisions: 0,
                hasModels: false,
                hasDecisions: false,
                canActivate: false,
              },
        ),
      })
    })

    await page.route('**/api/auth/bootstrap/can-register', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ canRegister: true }),
      })
    })

    await page.route('**/api/auth/bootstrap/register', async (route) => {
      registerPayload = route.request().postDataJSON() as Record<string, unknown>
      await route.fulfill({
        status: 200,
        headers: sessionResponseHeaders(issuedToken),
        body: JSON.stringify({
          token: issuedToken,
          user: {
            id: 'user-admin-1',
            email: 'ada@example.com',
            name: 'Ada Router',
            role: 'admin',
          },
        }),
      })
    })

    await page.route('**/api/auth/me', async (route) => {
      if (!(await hasSessionCookie(route.request(), issuedToken))) {
        await route.fulfill({ status: 401, body: 'Unauthorized' })
        return
      }
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user: {
            id: 'user-admin-1',
            email: 'ada@example.com',
            name: 'Ada Router',
            role: 'admin',
          },
        }),
      })
    })

    await page.route('**/api/setup/presets', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ presets: [] }),
      })
    })

    await page.route('**/api/settings', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(dashboardSettingsResponse()),
      })
    })

    await page.route('**/api/status', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          overall: 'healthy',
          deployment_type: 'local',
          services: [],
        }),
      })
    })

    await page.route('**/api/router/config/all', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          version: 'v0.5',
          providers: { models: [] },
          recipes: [{ name: 'default' }],
        }),
      })
    })

    await page.goto('/login')

    await expect(
      page.getByRole('heading', {
        name: 'Name your first administrator.',
      }),
    ).toBeVisible()
    await expect(page.getByRole('heading', { name: SIGN_IN_HEADING })).toHaveCount(0)

    await page.getByLabel('What should we call you?').fill('Ada Router')
    await page.getByRole('button', { name: 'Next' }).click()

    await expect(
      page.getByRole('heading', {
        name: 'Choose the administrator email.',
      }),
    ).toBeVisible()
    const bootstrapEmail = page.getByLabel('Admin email')
    await expect(bootstrapEmail).toHaveAttribute('autocomplete', 'username')
    await bootstrapEmail.fill('ada@example.com')
    await page.getByRole('button', { name: 'Next' }).click()

    await expect(
      page.getByRole('heading', {
        name: 'Secure the workspace.',
      }),
    ).toBeVisible()
    const bootstrapPassword = page.getByLabel('Password')
    await expect(bootstrapPassword).toHaveAttribute('autocomplete', 'new-password')
    await bootstrapPassword.fill('future-password')
    await page.getByRole('button', { name: 'Create admin and continue' }).click()

    await expect
      .poll(() => registerPayload)
      .toEqual({
        email: 'ada@example.com',
        password: 'future-password',
        name: 'Ada Router',
      })
    await expect.poll(() => setupStateRequestCount).toBeGreaterThanOrEqual(2)
    await expect(page).toHaveURL(/\/setup$/, { timeout: 12000 })
  })

  test('bootstrap registration with complete configuration continues to home', async ({ page }) => {
    test.slow()
    const issuedToken = 'complete-config-bootstrap-token'
    let registerRequestCount = 0

    await page.route('**/api/setup/state', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(baseSetupState),
      })
    })

    await page.route('**/api/auth/bootstrap/can-register', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ canRegister: true }),
      })
    })

    await page.route('**/api/auth/bootstrap/register', async (route) => {
      registerRequestCount += 1
      await route.fulfill({
        status: 200,
        headers: sessionResponseHeaders(issuedToken),
        body: JSON.stringify({
          token: issuedToken,
          user: {
            id: 'user-admin-1',
            email: 'ada@example.com',
            name: 'Ada Router',
            role: 'admin',
          },
        }),
      })
    })

    await page.route('**/api/auth/me', async (route) => {
      if (!(await hasSessionCookie(route.request(), issuedToken))) {
        await route.fulfill({ status: 401, body: 'Unauthorized' })
        return
      }
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user: {
            id: 'user-admin-1',
            email: 'ada@example.com',
            name: 'Ada Router',
            role: 'admin',
          },
        }),
      })
    })

    await page.route('**/api/settings', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(dashboardSettingsResponse()),
      })
    })

    await page.route('**/api/status', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          overall: 'healthy',
          deployment_type: 'local',
          services: [],
        }),
      })
    })

    await page.route('**/api/router/config/all', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          version: 'v0.5',
          providers: { models: [] },
          recipes: [{ name: 'default' }],
        }),
      })
    })

    await page.goto('/login')

    await expect(
      page.getByRole('heading', {
        name: 'Name your first administrator.',
      }),
    ).toBeVisible()

    await page.getByLabel('What should we call you?').fill('Ada Router')
    await page.getByRole('button', { name: 'Next' }).click()
    await page.getByLabel('Admin email').fill('ada@example.com')
    await page.getByRole('button', { name: 'Next' }).click()
    await page.getByLabel('Password').fill('future-password')
    await page.getByRole('button', { name: 'Create admin and continue' }).click()

    await expect.poll(() => registerRequestCount).toBe(1)
    await expect(page).toHaveURL(isHome, { timeout: 12000 })
  })

  test('login returns to the original protected route', async ({ page }) => {
    test.slow()

    await page.route('**/api/setup/state', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(baseSetupState),
      })
    })

    await page.route('**/api/auth/bootstrap/can-register', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ canRegister: false }),
      })
    })

    await page.route('**/api/auth/login', async (route) => {
      await route.fulfill({
        status: 200,
        headers: sessionResponseHeaders('status-flow-token'),
        body: JSON.stringify({
          token: 'status-flow-token',
          user: {
            id: 'user-admin-1',
            email: 'admin@example.com',
            name: 'Admin User',
            role: 'admin',
          },
        }),
      })
    })

    await page.route('**/api/auth/me', async (route) => {
      if (!(await hasSessionCookie(route.request(), 'status-flow-token'))) {
        await route.fulfill({ status: 401, body: 'Unauthorized' })
        return
      }
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user: {
            id: 'user-admin-1',
            email: 'admin@example.com',
            name: 'Admin User',
            role: 'admin',
          },
        }),
      })
    })

    await page.route('**/api/settings', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(dashboardSettingsResponse()),
      })
    })

    await page.route('**/api/status', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          overall: 'healthy',
          deployment_type: 'local',
          services: [],
        }),
      })
    })

    await page.route('**/api/mcp/servers', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify([]),
      })
    })

    await page.route('**/api/mcp/tools', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tools: [] }),
      })
    })

    await page.goto('/observe/status', { waitUntil: 'domcontentloaded' })
    await expect(page).toHaveURL(/\/login$/)
    await expect(page.getByText('You’ll continue to /observe/status')).toBeVisible()

    await page.getByPlaceholder('you@example.com').fill('admin@example.com')
    await page.getByPlaceholder('••••••••').fill('secret-password')
    await page.getByRole('button', { name: 'Sign in', exact: true }).click()
    await expect(page).toHaveURL(/\/observe\/status$/, { timeout: 12000 })
    await expect(page.getByRole('navigation', { name: 'Primary' })).toBeVisible()
  })

  for (const bootstrap of [false, true]) {
    test(`${bootstrap ? 'bootstrap' : 'login'} failures re-enable the form for retry`, async ({
      page,
    }) => {
      await page.route('**/api/setup/state', (route) => route.fulfill({ json: baseSetupState }))
      await page.route('**/api/auth/me', (route) => route.fulfill({ status: 401 }))
      await page.route('**/api/auth/bootstrap/can-register', (route) =>
        route.fulfill({ json: { canRegister: bootstrap } }),
      )
      let attempts = 0
      await page.route(`**/api/auth/${bootstrap ? 'bootstrap/register' : 'login'}`, (route) => {
        attempts += 1
        return route.fulfill({ status: 503, body: 'Session service unavailable' })
      })
      await page.goto('/login')
      if (bootstrap) {
        await page.getByLabel('What should we call you?').fill('Ada Router')
        await page.getByRole('button', { name: 'Next', exact: true }).click()
        await page.getByLabel('Admin email').fill('ada@example.com')
        await page.getByRole('button', { name: 'Next', exact: true }).click()
      } else {
        await page.getByLabel('Email', { exact: true }).fill('ada@example.com')
      }
      await page.getByLabel('Password', { exact: true }).fill('future-password')
      const submit = page.getByRole('button', {
        name: bootstrap ? 'Create admin and continue' : 'Sign in',
        exact: true,
      })
      await submit.click()
      // Sign-in answers a server failure in a few words of its own; bootstrap shows the server's.
      const failure = bootstrap ? 'Session service unavailable' : 'Couldn’t sign in. Try again.'
      await expect(page.getByText(failure, { exact: true })).toBeVisible()
      await expect(submit).toBeEnabled()
      await submit.click()
      await expect.poll(() => attempts).toBe(2)
      await expect(submit).toBeEnabled()
      await expect(page).toHaveURL(/\/login$/)
    })
  }

  test('an existing cookie session bypasses the sign-in form', async ({ page }) => {
    await mockAuthenticatedAppShell(page)
    await page.route('**/api/router/config/all', (route) =>
      route.fulfill({
        json: {
          version: 'v0.5',
          providers: { models: [] },
          recipes: [{ name: 'default' }],
        },
      }),
    )
    await page.goto('/login')
    await expect(page).toHaveURL(isHome)
    await expect(page.getByRole('navigation', { name: 'Primary' })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Sign in', exact: true })).toHaveCount(0)
  })

  test('setup mode keeps authenticated users on the setup wizard', async ({ page }) => {
    await mockAuthenticatedSession(page, { token: 'setup-mode-token' })

    await page.route('**/api/setup/state', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...baseSetupState,
          setupMode: true,
          canActivate: false,
        }),
      })
    })

    await page.route('**/api/settings', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(dashboardSettingsResponse({ setupMode: true })),
      })
    })

    await page.goto('/', { waitUntil: 'domcontentloaded' })

    await expect(page).toHaveURL(/\/setup$/)
  })

  test('read users inherit the readonly shell and lose MCP management and admin-only actions', async ({
    page,
  }) => {
    await mockAuthenticatedAppShell(page, {
      user: {
        id: 'user-read-1',
        email: 'reader@example.com',
        name: 'Read User',
        role: 'read',
      },
      settings: {
        readonlyMode: true,
        serverReadonly: true,
        runtimeConfigWritable: false,
        setupMode: false,
        platform: '',
        envoyUrl: '',
      },
    })

    await page.route('**/api/router/config/all', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          version: 'v0.5',
          providers: { models: [] },
          recipes: [{ name: 'default' }],
        }),
      })
    })

    await page.route('**/api/router/config/global', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      })
    })

    await page.route('**/api/router/config/yaml', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'text/plain' },
        body: 'version: v0.5\nproviders:\n  models: []\nrecipes:\n  - name: default\n',
      })
    })

    await page.goto('/config')
    await expect(page).toHaveURL(/\/settings\/router$/)
    await expect(page.getByRole('navigation', { name: 'Settings' })).toBeVisible()
    await expect(page.getByRole('link', { name: 'Users & access' })).toHaveCount(0)

    await page.goto('/builder')
    await expect(page).toHaveURL(/\/routing\/editor$/)
    const deployButton = page.getByRole('button', { name: 'Review & deploy' })
    await expect(deployButton).toBeDisabled()
    await deployButton.locator('..').hover()
    await expect(page.getByRole('tooltip')).toContainText(
      'Deploy is disabled by the server-wide read-only policy',
    )
  })

  test('read users see replay flow structure with payloads redacted in record view', async ({
    page,
  }) => {
    await mockAuthenticatedAppShell(page, {
      user: {
        id: 'user-read-1',
        email: 'reader@example.com',
        name: 'Read User',
        role: 'read',
      },
      settings: {
        readonlyMode: true,
        setupMode: false,
        platform: '',
        envoyUrl: '',
      },
    })

    await page.route('**/api/router/api/v1/observability/replays/*', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(redactedReplayRecordWithDetailedToolTrace),
      })
    })

    await page.goto('/observe/requests/replay-sensitive-1')

    const trace = page.getByRole('region', { name: 'Conversation', exact: true })
    await trace.locator('summary').filter({ hasText: 'Turn 1' }).click()
    await expect(trace.getByText('You', { exact: true })).toBeVisible()
    await expect(trace.getByText('Response', { exact: true })).toBeVisible()
    await trace
      .locator('summary')
      .filter({ hasText: /^fetch_price$/ })
      .click()
    await trace
      .locator('summary')
      .filter({ hasText: /^fetch_price result$/ })
      .click()
    await expect(trace.getByText('Content hidden · succeeded', { exact: true })).toBeVisible()
    // the tool call's arguments, the user's prompt and the final answer
    await expect(trace.getByText('Content hidden', { exact: true })).toHaveCount(3)
    await expect(page.getByText(/NVDA/)).toHaveCount(0)
    await expect(page.getByText('Confidential flow prompt 7A')).toHaveCount(0)
    await expect(page.getByText('Confidential tool result 7B')).toHaveCount(0)
    await expect(page.getByText('Confidential final answer 7C')).toHaveCount(0)
  })

  test('write users can inspect replay flow details in record view', async ({ page }) => {
    await mockAuthenticatedAppShell(page, {
      user: {
        id: 'user-write-1',
        email: 'writer@example.com',
        name: 'Write User',
        role: 'write',
      },
      settings: {
        readonlyMode: false,
        setupMode: false,
        platform: '',
        envoyUrl: '',
      },
    })

    await page.route('**/api/router/api/v1/observability/replays/*', async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(replayRecordWithDetailedToolTrace),
      })
    })

    await page.goto('/observe/requests/replay-sensitive-1')

    const trace = page.getByRole('region', { name: 'Conversation', exact: true })
    await trace.locator('summary').filter({ hasText: 'Turn 1' }).click()
    await trace
      .locator('summary')
      .filter({ hasText: /^fetch_price$/ })
      .click()
    await trace
      .locator('summary')
      .filter({ hasText: /^fetch_price result$/ })
      .click()
    await expect(trace.getByText('You', { exact: true })).toBeVisible()
    await expect(trace.getByText('Response', { exact: true })).toBeVisible()
    await expect(trace.locator('pre').filter({ hasText: 'NVDA' })).toBeVisible()
    await expect(
      trace.getByText('Confidential flow prompt 7A', { exact: true }).last(),
    ).toBeVisible()
    await expect(trace.getByText('Confidential tool result 7B')).toBeVisible()
    await expect(trace.getByText('Confidential final answer 7C')).toBeVisible()
  })

  test('authenticated admins can open the users page', async ({ page }) => {
    await mockAuthenticatedAppShell(page)

    await page.route(/\/api\/admin\/users(?:\?.*)?$/, async (route) => {
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          users: [
            {
              id: 'user-admin-1',
              email: 'admin@example.com',
              name: 'Admin User',
              role: 'admin',
              status: 'active',
            },
          ],
        }),
      })
    })

    await page.goto('/users')

    await expect(page).toHaveURL(/\/users$/)
    await expect(page.getByRole('heading', { name: 'Users' })).toBeVisible()
  })

  test('protected browser transports carry no reusable credential', async ({ page }) => {
    await mockAuthenticatedAppShell(page, { token: 'transport-auth-token' })

    const observabilityReads: { url: string; authorization: string | null }[] = []
    await page.route('**/embedded/prometheus/api/v1/**', async (route) => {
      const request = route.request()
      observabilityReads.push({
        url: request.url(),
        authorization: await request.headerValue('authorization'),
      })
      await route.fulfill({
        json: {
          status: 'success',
          data: {
            resultType: request.url().includes('/query_range') ? 'matrix' : 'vector',
            result: [],
          },
        },
      })
    })

    await page.goto('/observe/metrics')
    await expect(page.getByRole('heading', { name: 'Metrics', exact: true })).toBeVisible()
    await expect.poll(() => observabilityReads.length).toBeGreaterThan(0)

    const urls = await page.evaluate(() => {
      const source = new EventSource('/api/events')
      const sourceUrl = source.url
      source.close()

      const wsProtocol = window.location.protocol === 'https:' ? 'wss' : 'ws'
      const socket = new WebSocket(
        `${wsProtocol}://${window.location.host}/embedded/grafana/api/live/ws`,
      )
      const socketUrl = socket.url
      socket.close()

      return {
        cookie: document.cookie,
        storageKeys: Object.keys(window.localStorage),
        sourceUrl,
        socketUrl,
      }
    })

    // Proves cookies really were seeded, so the vsr_session assertion below means
    // "HttpOnly hides it" rather than "no cookies exist".
    expect(urls.cookie).toContain('vsr_csrf')
    expect(urls.cookie).not.toContain('vsr_session')

    expect(urls.storageKeys).not.toContain('vsr_auth_token')

    // Issue #2465's first acceptance criterion, asserted directly.
    for (const read of observabilityReads) {
      expect(read.url).not.toContain('authToken')
      expect(read.authorization).toBeNull()
    }
    expect(urls.sourceUrl).not.toContain('authToken')
    expect(urls.socketUrl).not.toContain('authToken')
  })

  test('state-changing requests carry a CSRF token', async ({ page }) => {
    await mockAuthenticatedAppShell(page)

    let seenHeader: string | undefined
    await page.route(/\/api\/admin\/users(?:\?.*)?$/, async (route) => {
      if (route.request().method() === 'POST') {
        seenHeader = route.request().headers()['x-csrf-token']
      }
      await route.fulfill({
        status: 200,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ users: [] }),
      })
    })

    await page.goto('/users')
    await expect(page).toHaveURL(/\/users$/)

    // Through window.fetch, which is the wrapper the app installs at startup.
    await page.evaluate(async () => {
      await fetch('/api/admin/users', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: 'new@example.com' }),
      })
    })

    expect(seenHeader).toBe(TEST_CSRF_TOKEN)
  })
})
