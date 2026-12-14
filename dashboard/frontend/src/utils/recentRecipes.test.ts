import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { lastExistingRecipe, readRecentRecipes, rememberRecipe } from './recentRecipes'

describe('recent recipes', () => {
  let store: Map<string, string>
  const original = (globalThis as { window?: unknown }).window

  beforeEach(() => {
    store = new Map()
    ;(globalThis as { window?: unknown }).window = {
      localStorage: {
        getItem: (key: string) => store.get(key) ?? null,
        setItem: (key: string, value: string) => void store.set(key, value),
      },
    }
  })
  afterEach(() => {
    ;(globalThis as { window?: unknown }).window = original
  })

  it('keeps the five most recent choices, newest first, without repeats', () => {
    let recent: string[] = []
    for (const id of ['a', 'b', 'c', 'a', 'd', 'e', 'f']) recent = rememberRecipe(id, recent)
    expect(recent).toEqual(['f', 'e', 'd', 'a', 'c'])
    expect(readRecentRecipes()).toEqual(recent)
  })

  it('opens on the newest remembered recipe that still exists', () => {
    expect(lastExistingRecipe(['gone', 'kept', 'other'], (id) => id !== 'gone')).toBe('kept')
    expect(lastExistingRecipe([], () => true)).toBe('')
  })

  it('ignores storage that is corrupt or unavailable', () => {
    store.set('vsr.routing.recentRecipes', '{not json')
    expect(readRecentRecipes()).toEqual([])
    ;(globalThis as { window?: unknown }).window = {
      localStorage: {
        getItem: () => {
          throw new Error('denied')
        },
        setItem: () => {
          throw new Error('denied')
        },
      },
    }
    expect(readRecentRecipes()).toEqual([])
    expect(rememberRecipe('a', [])).toEqual(['a'])
  })
})
