import { describe, expect, it } from 'vitest'
import type { RouterConfig } from './dashboardPageTypes'
import { decisionDeploymentRows, groupTaskBindings } from './decisionDeploymentRows'
import { decisionStageStatus } from './decisionModelManagement'
import type { DecisionTaskBinding, DecisionTasks } from './useDecisionTasks'

const config = {
  global: {
    model_catalog: {
      system: { decision_model: { deployment: 'remote-decider' } },
      deployments: {
        'remote-decider': {
          provider: 'systemone',
          endpoint: 'https://decisions.example.test/v1/systemone',
          model: 'synthetic-decider',
        },
      },
    },
  },
} as unknown as RouterConfig

const binding = (recipe: string, consumer: string): DecisionTaskBinding =>
  ({ recipe, consumer, task_id: consumer, deployment: 'remote-decider' }) as DecisionTaskBinding

const tasks = {
  default_deployment: 'remote-decider',
  tasks: [],
  // The Router's task view says not ready: it cannot list an external API.
  deployments: [{ deployment: 'remote-decider', model: 'synthetic-decider', ready: false }],
  bindings: [
    binding('recipe-a', 'user_feedback'),
    binding('recipe-b', 'user_feedback'),
    binding('recipe-c', 'user_feedback'),
    binding('recipe-a', 'turn_relation'),
    binding('recipe-b', 'turn_relation'),
    binding('recipe-a', 'difficulty'),
  ],
} as unknown as DecisionTasks

const observations = {
  records: 60,
  requests: 40,
  failed: 2,
  timed_out: 1,
  models: [{ model: 'synthetic-decider', calls: 40, requests: 40, failed: 2, timed_out: 1 }],
  questions: [],
  answers: [],
  latency: [
    {
      deployment: 'remote-decider',
      calls: 40,
      timeouts: 1,
      failures: 2,
      p50_ms: 180,
      p95_ms: 420,
    },
  ],
}

describe('an external decision API deployment', () => {
  it('reports no replicas, device or engine, and is ready when its calls answer', () => {
    const [row] = decisionDeploymentRows({
      config,
      inventory: { deployments: [] },
      activation: null,
      tasks,
      observations,
    })
    expect(row.kind).toBe('systemone')
    expect(row.observed).toBeUndefined()
    expect(row.device).toBe('External API')
    expect(row.external?.endpoint).toBe('https://decisions.example.test/v1/systemone')
    expect(row.external?.health).toMatchObject({
      requests: 40,
      answered: 38,
      timedOut: 1,
      p50: 180,
    })
    expect(row.progress).toMatchObject({ stage: 'ready', external: true })
    expect(row.progress.details.ready).toBe('95% of 40 recent requests answered')
    expect(decisionStageStatus(row.progress)).toEqual({ tone: 'success', label: 'Answering' })
  })

  it('waits for Router Replay rather than a runtime that never runs it', () => {
    const [row] = decisionDeploymentRows({
      config,
      inventory: { deployments: [] },
      activation: { activation_status: 'active' },
      tasks,
    })
    expect(row.progress).toMatchObject({ stage: 'activated', pending: 'Waiting for Router Replay' })
    expect(row.progress.pending).not.toMatch(/runtime/i)
  })
})

describe('task bindings', () => {
  it('groups one task bound in many recipes under its name, most bound first', () => {
    expect(groupTaskBindings(tasks.bindings)).toEqual([
      { name: 'user_feedback', count: 3 },
      { name: 'turn_relation', count: 2 },
      { name: 'difficulty', count: 1 },
    ])
  })
})
