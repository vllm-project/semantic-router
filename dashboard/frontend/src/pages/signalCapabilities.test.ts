import { describe, expect, it } from 'vitest'
import { getSignalFieldSchema } from '../lib/dslSchemas'
import {
  decisionQuestionTypes,
  signalAvailability,
  signalCapabilitySchema,
} from './signalCapabilities'
import type { DecisionTasks } from './useDecisionTasks'
import { DECISION_RUNTIME_CATALOG } from './decisionRuntimeCatalog'

function catalog(): DecisionTasks {
  const data: DecisionTasks = {
    default_deployment: 'primary',
    tasks: [],
    deployments: [],
    bindings: [],
    default_bindings: { domain: { deployment: 'primary' } },
  }
  for (const [id, kind, type, binding] of [
    ['domain', 'signal', 'domain', 'domain'],
    ['pii_presence', 'plugin', 'masking', 'pii'],
    ['pii_spans', 'signal', 'pii', 'pii'],
  ] as const)
    data.tasks.push({
      id,
      title: id,
      description: '',
      stage: 'request',
      input: 'text',
      output: 'choice',
      full_input: true,
      template: { state: '', questions: {} },
      consumers: [{ kind, type, binding }],
    })
  data.deployments.push({
    deployment: 'primary',
    model: 'provider/judgment',
    ready: false,
    native_question_types: ['choice', 'noul'],
    tasks: data.tasks.map((task) => ({
      task_id: task.id,
      supported: task.id === 'pii_spans',
      reason: 'Unsupported native question',
      quality: 'unevaluated',
    })),
  })
  return data
}

describe('signal capability admission', () => {
  it('uses task capabilities, not readiness or model family', () => {
    const data = catalog()
    expect(signalAvailability(data, { recipe: 'default' }, 'domain').supported).toBe(false)
    expect(signalAvailability(data, { recipe: 'default' }, 'pii').supported).toBe(true)
    expect(signalAvailability(data, { recipe: 'default' }, 'keyword').supported).toBe(true)
  })
  it('honors explicit specialist overrides before default capabilities', () => {
    const data = catalog()
    data.global_bindings = { domain: { deployment: 'specialist' } }
    expect(signalAvailability(data, { recipe: 'private' }, 'domain').supported).toBe(true)
    expect(
      signalAvailability(data, { recipe: 'private', globalBindings: {} }, 'domain').supported,
    ).toBe(false)
    expect(
      signalAvailability(
        data,
        { recipe: 'private', bindings: { domain: { deployment: 'primary' } } },
        'domain',
      ).supported,
    ).toBe(false)
  })
  it('isolates a named recipe and does not borrow another recipe binding', () => {
    const data = catalog()
    data.bindings.push({
      task_id: 'domain',
      recipe: 'other',
      consumer: 'domain',
      source: 'recipe',
      deployment: 'specialist',
      model: '',
      ready: true,
      editable: true,
      path: [],
      binding: { deployment: 'specialist' },
    })
    expect(signalAvailability(data, { recipe: 'private' }, 'domain').supported).toBe(false)
  })
  it('allows composed Set through Noul but blocks unsupported Score and Span', () => {
    const data = catalog()
    const scope = { recipe: 'default' }
    expect(decisionQuestionTypes(data, scope, {})).toEqual(['choice', 'noul', 'set'])
    expect(
      signalAvailability(data, scope, 'systemone', { question: { type: 'set' } }).supported,
    ).toBe(true)
    expect(
      signalAvailability(data, scope, 'systemone', { question: { type: 'score' } }).supported,
    ).toBe(false)
    const schema = signalCapabilitySchema(
      getSignalFieldSchema('systemone'),
      decisionQuestionTypes(data, scope, {}),
    )
    const questionType = schema
      .find((item) => item.key === 'question')
      ?.fields?.find((item) => item.key === 'type')
    expect(questionType?.disabledOptions).toHaveProperty('score')
    expect(questionType?.disabledOptions).toHaveProperty('span')
    expect(questionType?.disabledOptions).not.toHaveProperty('set')
  })
  it('checks media against the effective deployment and leaves unknown metadata to the Router', () => {
    const data = catalog()
    const names = ['mobius-1-flash', 'vela3-fast-vision', 'vela3-fast']
    for (const name of names) {
      const model = DECISION_RUNTIME_CATALOG.find((item) => item.name === name)!
      data.deployments.push({
        deployment: name,
        model: model.id,
        ready: true,
        native_question_types: [...model.questionTypes],
        modalities: [...model.modalities],
        tasks: [],
      })
    }
    data.deployments.push({
      deployment: 'external',
      model: 'remote',
      ready: true,
      native_question_types: ['noul'],
      modalities: null,
      tasks: [],
    })
    const fields = { question: { type: 'noul' }, input: { video: true } }
    const check = (deployment: string, input: Record<string, boolean> = fields.input) =>
      signalAvailability(data, { recipe: 'default', defaultDeployment: deployment }, 'systemone', {
        ...fields,
        input,
      })
    expect(check(names[0]).supported).toBe(true)
    expect(check(names[1]).reason).toContain('video')
    expect(check(names[2]).reason).toContain(names[2])
    expect(check(names[0]).supported).toBe(true)
    expect(check(names[1], { image: true }).supported).toBe(true)
    expect(check(names[2], { image: true }).supported).toBe(false)
    expect(check(names[2], {}).supported).toBe(true)
    expect(check('external').supported).toBe(true)
    expect(check('external', { audio: true }).reason).toContain('Turn off audio')
    const external = data.deployments.find((item) => item.deployment === 'external')!
    external.schema_excludes_video = true
    expect(check('external').reason).toContain('video')
    expect(check('external', { image: true }).supported).toBe(true)
    expect(
      signalAvailability(data, { recipe: 'default', defaultDeployment: names[2] }, 'systemone', {
        ...fields,
        deployment: names[0],
      }).supported,
    ).toBe(true)
    data.deployments.find((item) => item.deployment === names[0])!.fallback_modalities = [
      { deployment: names[1], modalities: ['text', 'image'] },
    ]
    expect(check(names[0]).reason).toContain(names[1])
  })
  it('reads bindings written as deployment names under signal-type keys', () => {
    const data = catalog()
    data.global_bindings = { domain: 'specialist' }
    expect(signalAvailability(data, { recipe: 'private' }, 'domain').supported).toBe(true)
    expect(
      signalAvailability(data, { recipe: 'private', bindings: { domain: 'primary' } }, 'domain')
        .supported,
    ).toBe(false)
  })
  it('answers a rule from its own deployment before its binding', () => {
    const data = catalog()
    const scope = { recipe: 'private', bindings: { domain: 'primary' } }
    expect(signalAvailability(data, scope, 'domain').supported).toBe(false)
    expect(signalAvailability(data, scope, 'domain', { deployment: 'specialist' }).supported).toBe(
      true,
    )
    expect(
      signalAvailability(data, { recipe: 'private' }, 'domain', { deployment: 'primary' })
        .supported,
    ).toBe(false)
  })
  it('leaves an external deployment with unknown task capabilities to the Router', () => {
    const data = catalog()
    data.deployments.push({
      deployment: 'external',
      model: 'remote',
      ready: false,
      native_question_types: ['noul'],
      task_capabilities_unknown: true,
      tasks: [],
    })
    expect(
      signalAvailability(data, { recipe: 'private', bindings: { domain: 'external' } }, 'domain')
        .supported,
    ).toBe(true)
  })
  it('does not guess an unavailable model capability', () => {
    expect(signalAvailability(null, { recipe: 'default' }, 'domain').supported).toBe(false)
    expect(
      signalAvailability(catalog(), { recipe: 'default' }, 'systemone', { deployment: 'missing' })
        .supported,
    ).toBe(false)
  })
})
