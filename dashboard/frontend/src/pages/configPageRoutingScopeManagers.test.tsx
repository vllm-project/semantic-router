import { createElement, type ReactElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'

import { TooltipProvider } from '../ui'

import ConfigPageDecisionsSection from './ConfigPageDecisionsSection'
import ConfigPageProjectionsSection from './ConfigPageProjectionsSection'
import ConfigPageSignalsSection from './ConfigPageSignalsSection'
import type { ConfigData } from './configPageSupport'

const config: ConfigData = {
  providers: { models: [] },
  routing: { decisions: [] },
  entrypoints: [
    { model_names: ['vllm-sr/balanced'], recipe: 'balanced' },
    { model_names: ['vllm-sr/private'], recipe: 'privacy' },
  ],
  recipes: [
    {
      name: 'balanced',
      routing: {
        projections: {
          scores: [{ name: 'balanced-score', method: 'weighted_sum', inputs: [] }],
          mappings: [],
          partitions: [],
        },
        signals: {
          keywords: [
            {
              name: 'balanced-keyword',
              operator: 'OR',
              keywords: ['balanced'],
              case_sensitive: false,
            },
          ],
        },
        decisions: [
          {
            name: 'balanced-route',
            description: 'Balanced route',
            priority: 100,
            rules: {
              operator: 'AND',
              conditions: [{ type: 'keyword', name: 'balanced-keyword' }],
            },
            modelRefs: [{ model: 'model-a', use_reasoning: false }],
          },
        ],
      },
    },
    {
      name: 'privacy',
      routing: {
        projections: {
          scores: [{ name: 'private-score', method: 'weighted_sum', inputs: [] }],
          mappings: [],
          partitions: [],
        },
        signals: {
          pii: [{ name: 'private-pii', predicate: { gte: 0.8 } }],
        },
        decisions: [
          {
            name: 'private-route',
            description: 'Private route',
            priority: 100,
            rules: {
              operator: 'AND',
              conditions: [{ type: 'pii', name: 'private-pii' }],
            },
            modelRefs: [{ model: 'model-a', use_reasoning: false }],
          },
        ],
      },
    },
  ],
}

const render = (element: ReactElement, path = '/') =>
  renderToStaticMarkup(
    createElement(
      TooltipProvider,
      null,
      createElement(MemoryRouter, { initialEntries: [path] }, element),
    ),
  )

describe('recipe-aware config managers', () => {
  it('shows the first reachable recipe signals instead of an empty default profile', () => {
    const markup = render(
      createElement(ConfigPageSignalsSection, {
        config,
        configETag: null,
        isReadonly: false,
        signalsSearch: '',
        onSignalsSearchChange: vi.fn(),
        saveConfig: vi.fn(),
        openEditModal: vi.fn(),
        openViewModal: vi.fn(),
      }),
    )

    expect(markup).toContain('vllm-sr/balanced')
    expect(markup).toContain('balanced-keyword')
    expect(markup).not.toContain('private-pii')
  })

  it('shows recipe-owned decisions with an explicit recipe selector', () => {
    const markup = render(
      createElement(ConfigPageDecisionsSection, {
        config,
        configETag: null,
        isReadonly: false,
        decisionsSearch: '',
        onDecisionsSearchChange: vi.fn(),
        saveConfig: vi.fn(),
        openEditModal: vi.fn(),
        openViewModal: vi.fn(),
        removeDecisionByName: vi.fn(),
        models: [],
      }),
    )

    expect(markup).toContain('aria-label="Recipe"')
    expect(markup).toContain('vllm-sr/balanced')
    expect(markup).toContain('balanced-route')
    expect(markup).not.toContain('private-route')
  })

  it('shows recipe-owned projections through the same recipe selector', () => {
    const markup = render(
      createElement(ConfigPageProjectionsSection, {
        config,
        configETag: null,
        isReadonly: false,
        saveConfig: vi.fn(),
        openEditModal: vi.fn(),
        openViewModal: vi.fn(),
      }),
    )

    expect(markup).toContain('aria-label="Recipe"')
    expect(markup).toContain('vllm-sr/balanced')
    expect(markup).toContain('balanced-score')
    expect(markup).not.toContain('private-score')
  })
})

describe('recipe selection in the URL', () => {
  it('opens the recipe named in ?recipe and its scores tab', () => {
    const markup = render(
      createElement(ConfigPageProjectionsSection, {
        config,
        configETag: null,
        isReadonly: false,
        saveConfig: vi.fn(),
      }),
      '/routing/projections?recipe=privacy&tab=scores',
    )
    expect(markup).toContain('private-score')
    expect(markup).not.toContain('balanced-score')
  })

  it('hides create actions in read-only mode', () => {
    const markup = render(
      createElement(ConfigPageDecisionsSection, {
        config,
        configETag: null,
        isReadonly: true,
        decisionsSearch: '',
        onDecisionsSearchChange: vi.fn(),
        saveConfig: vi.fn(),
        models: [],
      }),
    )
    expect(markup).toContain('balanced-route')
    expect(markup).not.toContain('New decision')
  })
})
