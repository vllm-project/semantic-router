import type { Page } from '@playwright/test'

import {
  REPLAY_RECORDS,
  REPLAY_RUN,
  REPLAY_SESSION,
} from '../../src/pages/insightsSessionReplayFixtures'
import type { RunResponse, RunSummary } from '../../src/pages/insightsRunTypes'
import { mockAuthenticatedAppShell } from './auth'

export { REPLAY_RECORDS, REPLAY_RUN, REPLAY_SESSION }

/** A Codex session the Router keyed by how its conversation starts, beside the replayed one. */
export const KEYED_SESSION = 'key_7c41d2:cc-start-e939a0c78d77f163'

const keyedRun: RunSummary = {
  ...REPLAY_RUN.run,
  session_id: KEYED_SESSION,
  harness: 'codex',
  calls: 4,
  started_at: '2026-12-13T09:12:00Z',
  ended_at: '2026-12-13T09:15:30Z',
  duration_ms: 210_000,
  agents: [REPLAY_RUN.run.agents[0]],
  models: [{ name: 'Claude-Haiku-5-5', value: 4 }],
  events: { tool_loop: 2 },
}

export const REPLAY_SESSIONS: RunSummary[] = [REPLAY_RUN.run, keyedRun]

/**
 * The Router's Replay API for the session replay: the sessions list, the
 * replayed session's run, and its records a newest-first page at a time, as
 * the list API serves them with showDetails=false. `records` lets a test add
 * fields a Router should never send in that form.
 */
export async function mockSessionReplay(
  page: Page,
  {
    records = REPLAY_RECORDS,
    reads,
    run = REPLAY_RUN,
  }: { records?: Record<string, unknown>[]; reads?: URLSearchParams[]; run?: RunResponse } = {},
) {
  await mockAuthenticatedAppShell(page)
  const newestFirst = [...records].reverse()
  await page.route(/\/api\/router\/api\/v1\/observability\/replays(\?|$)/, (route) => {
    const query = new URL(route.request().url()).searchParams
    reads?.push(query)
    const session = query.get('session_id')
    const matches = session
      ? newestFirst.filter((record) => record.session_id === session)
      : newestFirst
    const limit = Number(query.get('limit') ?? 20)
    const offset = Number(query.get('offset') ?? 0)
    const data = matches.slice(offset, offset + limit)
    return route.fulfill({
      json: {
        object: 'router_replay.list',
        count: data.length,
        total: matches.length,
        limit,
        offset,
        has_more: offset + limit < matches.length,
        data,
      },
    })
  })
  await page.route('**/api/router/api/v1/observability/replays/runs*', (route) => {
    const query = new URL(route.request().url()).searchParams
    const limit = Number(query.get('limit') ?? 25)
    const offset = Number(query.get('offset') ?? 0)
    const data = REPLAY_SESSIONS.slice(offset, offset + limit)
    return route.fulfill({
      json: {
        object: 'router_replay.runs',
        count: data.length,
        total: REPLAY_SESSIONS.length,
        limit,
        offset,
        has_more: offset + limit < REPLAY_SESSIONS.length,
        data,
      },
    })
  })
  await page.route('**/api/router/api/v1/observability/replays/run?*', (route) => {
    const session = new URL(route.request().url()).searchParams.get('session_id')
    return session === REPLAY_SESSION
      ? route.fulfill({ json: run })
      : route.fulfill({ status: 404, json: { error: 'run not found' } })
  })
  await page.route('**/api/router/api/v1/observability/replays/models', (route) =>
    route.fulfill({ json: { object: 'list', data: [] } }),
  )
}
