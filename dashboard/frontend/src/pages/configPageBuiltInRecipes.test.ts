import { describe, expect, it } from 'vitest'

import { builtInRecipeSetup } from './configPageBuiltInRecipes'

describe('built-in recipe setup', () => {
  it('starts the recipe in the recipe setup, or writes its configuration', () => {
    expect(builtInRecipeSetup('software-engineering')).toEqual({
      serve: 'vllm-sr serve --recipe software-engineering',
      export: 'vllm-sr recipe export software-engineering --output config.yaml',
      page: 'https://recipes.vllm-sr.ai/r/software-engineering',
    })
  })
})
