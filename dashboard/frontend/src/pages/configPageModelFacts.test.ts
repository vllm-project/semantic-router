import { describe, expect, it } from 'vitest'

import generatedCatalog from '../modelCatalogDocument'
import type { BuiltInModelCatalog } from '../types/modelCatalog'
import {
  canonicalizeConfigForManagerSave as save,
  projectCanonicalConfigForManager,
} from './configPageCanonicalization'
import type { ConnectedModelInput } from './ConfigPageConnectModelsDialog'
import {
  buildAddedModelConfig,
  buildConnectedModelsConfig,
  buildDeletedModelsConfig,
  buildEditedModelConfig,
} from './configPageModelMutations'
import { getNormalizedModels } from './configPageModelNormalization'
import { editModelFormData, newModelFormData } from './configPageModelsSectionSupport'
import type { ConfigData } from './configPageSupport'

const catalog = generatedCatalog as unknown as BuiltInModelCatalog
const entry = (id: string) => catalog.models.find((model) => model.id === id)!
const builtIn = entry('zai/glm-5.3-flash')
const other = entry('ai21/jamba2-mini')

// Two aliases of one catalog entry. The Router reads the facts on `eu` for both
// and rejects a configuration that states facts on both.
const backend_refs = [{ provider: 'vllm', endpoint: 'localhost:8000' }]
const us = { name: 'us', catalog: builtIn.id, backend_refs }
const facts = { description: 'EU deployment', max_output_tokens: 8192 }
const eu = { name: 'eu', catalog: builtIn.id, backend_refs, ...facts }
const config = (...models: object[]): ConfigData =>
  ({
    version: 'v0.5',
    providers: { models },
    recipes: [{ name: 'default', decisions: [] }],
  }) as unknown as ConfigData

const load = (saved: ConfigData) => {
  const view = projectCanonicalConfigForManager(saved)
  return { view, models: getNormalizedModels(view, catalog) }
}
const edit = (saved: ConfigData, name: string, change: Record<string, unknown>) => {
  const { view, models } = load(saved)
  const model = models.find((candidate) => candidate.name === name)!
  return save(buildEditedModelConfig(view, model, { ...editModelFormData(model), ...change }))
}
const remove = (saved: ConfigData, name: string) => {
  const { view, models } = load(saved)
  return save(buildDeletedModelsConfig(view, models, [name]))
}

describe('the facts of catalog-backed models', () => {
  it('are shown on every alias of the entry, over what the catalog states', () => {
    const shown = load(config(us, eu)).models.map((model) => [
      model.name,
      model.description,
      model.param_size,
    ])
    expect(shown).toEqual([
      ['us', 'EU deployment', builtIn.parameter_size],
      ['eu', 'EU deployment', builtIn.parameter_size],
    ])
  })

  it('stay on their alias in a save that edits no model', () => {
    expect(save(load(config(us, eu)).view)).toEqual(config(us, eu))
  })

  it.each(['us', 'eu'])('take an edit of %s on the alias that states them', (name) => {
    const description = 'Edited'
    expect(edit(config(us, eu), name, { description })).toEqual(config(us, { ...eu, description }))
  })

  it('stay with the last alias of the entry, and go with it', () => {
    const rest = remove(config(us, eu), 'eu')
    expect(rest).toEqual(config({ ...us, ...facts }))
    expect(remove(rest, 'us')).toEqual(config())
  })

  it('go with the alias that states them to another entry, or to none', () => {
    let saved = config(eu)
    for (const next of [other, undefined, builtIn]) {
      saved = edit(saved, 'eu', { catalog: next?.id ?? '' })
      expect(saved.providers?.models).toEqual([expect.objectContaining(facts)])
      expect(load(saved).models).toEqual([
        expect.objectContaining({
          catalog: next?.id,
          description: 'EU deployment',
          param_size: next?.parameter_size,
          context_window_size: next?.limits?.context_window_size,
        }),
      ])
    }
  })

  it('stay with the aliases that remain when one moves to another entry', () => {
    const catalog = other.id
    expect(edit(config(us, eu), 'eu', { catalog })).toEqual(
      config({ ...us, ...facts }, { ...eu, catalog }),
    )
    expect(edit(config(us, eu), 'us', { catalog })).toEqual(config({ ...us, catalog }, eu))
  })

  it('keep what a new alias of the entry leaves empty', () => {
    const { view, models } = load(config(eu))
    const form = { ...newModelFormData(), catalog: builtIn.id, tags: ['new'] }
    const input = {
      provider: { id: 'vllm' },
      modelIds: ['us'],
      modelNames: {},
      catalogModels: { us: builtIn.id },
      providerModelIds: {},
      metadata: { description: undefined, tags: ['new'] },
    } as unknown as ConnectedModelInput
    for (const next of [
      buildAddedModelConfig(view, 'us', form),
      buildConnectedModelsConfig(view, models, input),
    ])
      expect(save(next).providers?.models[0]).toEqual({ ...eu, tags: ['new'] })
  })
})
