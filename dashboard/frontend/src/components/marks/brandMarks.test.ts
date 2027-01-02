import { describe, expect, it } from 'vitest'

import { providers } from '../../../../../website/static/model-catalog/catalog.json'
import {
  MARKS,
  ON_PREM_PROVIDERS,
  harnessMark,
  isOnPrem,
  markProps,
  modelVendor,
  monogram,
  parseMark,
} from './brandMarks'

describe('brand marks', () => {
  it('parses a mark without its title, keeping its paint and gradients', () => {
    const mark = parseMark(
      '<svg fill="currentColor" fill-rule="evenodd" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><title>Brand</title><path d="M0 0h1" fill="url(#g-1)"></path><defs><linearGradient id="g-1" x1="0"><stop stop-color="#fff"></stop></linearGradient></defs></svg>',
    )
    expect(mark.viewBox).toBe('0 0 24 24')
    expect(mark.mono).toBe(true)
    expect(mark.paint).toEqual({ fill: 'currentColor', 'fill-rule': 'evenodd' })
    expect(mark.nodes.map((node) => node.tag)).toEqual(['path', 'defs'])
    expect(mark.nodes[1].children[0].children[0]).toEqual({
      tag: 'stop',
      attrs: { 'stop-color': '#fff' },
      children: [],
    })
  })

  it('gives each drawn copy its own gradient ids, under React names', () => {
    expect(markProps({ id: 'g-1', x1: '0' }, 'r7')).toEqual({ id: 'g-1-r7', x1: '0' })
    expect(markProps({ fill: 'url(#g-1)', 'fill-rule': 'evenodd' }, 'r7')).toEqual({
      fill: 'url(#g-1-r7)',
      fillRule: 'evenodd',
    })
    expect(markProps({ 'stop-color': '#fff', style: 'x', xmlns: 'y' }, 'r7')).toEqual({
      stopColor: '#fff',
    })
  })

  it('inlines every mark from its source, unaltered in shape', () => {
    for (const [id, mark] of Object.entries(MARKS)) {
      // LobeHub's marks share its 24-unit grid; Pi's own file keeps the grid it was drawn on.
      expect(mark.viewBox, id).toBe(id === 'pi' ? '0 0 560 560' : '0 0 24 24')
      expect(
        mark.nodes.some((node) => node.tag === 'path'),
        id,
      ).toBe(true)
    }
    expect(MARKS.openai.mono).toBe(true)
    expect(MARKS.claude.mono).toBe(false)
  })

  it('names a vendor only from what the model name says', () => {
    const product = (model: string) => modelVendor(model)?.product ?? null
    expect(product('Claude-Sonnet-5-5')).toBe('Claude')
    expect(product('anthropic/claude-opus-5.5')).toBe('Claude')
    expect(product('gpt-5.6-terra')).toBe('GPT')
    expect(product('openai/gpt-oss-120b')).toBe('GPT')
    expect(product('o3-mini')).toBe('GPT')
    expect(product('gemini-4-hydrogen')).toBe('Gemini')
    expect(product('google/gemma-4-31b-it')).toBe('Gemma')
    expect(product('Kimi-K3.1-Pro')).toBe('Kimi')
    expect(product('moonshotai/kimi-k3')).toBe('Kimi')
    expect(product('qwen3-8b')).toBeNull()
    expect(product('fast-model')).toBeNull()
    expect(product('pro3')).toBeNull()
    expect(monogram('qwen/qwen3-8b')).toBe('Q')
    expect(monogram('--')).toBe('?')
  })

  it('marks the harnesses the Router identifies, by id or alias', () => {
    expect(harnessMark('claude_code')).toBe('claude_code')
    expect(harnessMark('claudecode')).toBe('claude_code')
    expect(harnessMark('codex')).toBe('codex')
    expect(harnessMark('opencode')).toBe('opencode')
    expect(harnessMark('Open-Claw')).toBe('openclaw')
    expect(harnessMark('antigravity')).toBe('antigravity')
    expect(harnessMark('agy')).toBe('antigravity')
    expect(harnessMark('deepseek-harness')).toBe('deepseek')
    expect(harnessMark('dsh')).toBe('deepseek')
    expect(harnessMark('pi')).toBe('pi')
    expect(MARKS.pi.nodes).toHaveLength(3)
    expect(harnessMark('copilot_cli')).toBe('github_copilot')
    expect(harnessMark('copilot')).toBeNull()
    expect(harnessMark('cursor')).toBeNull()
    expect(harnessMark('')).toBeNull()
  })

  it('counts as on-prem exactly the engines the model catalog lists as run by the operator', () => {
    const runtimes = providers
      .filter(
        (provider) =>
          (provider.category === 'start_here' || provider.category === 'private_runtime') &&
          !provider.id.endsWith('-compatible'),
      )
      .map((provider) => provider.id)
      .sort()
    expect([...ON_PREM_PROVIDERS].sort()).toEqual(runtimes)
    expect(isOnPrem('gemma-4-31b-it', { 'gemma-4-31b-it': 'vllm' })).toBe(true)
    expect(isOnPrem('Claude-Sonnet-5-5', { 'Claude-Sonnet-5-5': 'anthropic' })).toBe(false)
    expect(isOnPrem('a', { a: 'openai-compatible' })).toBe(false)
    expect(isOnPrem('unconfigured', {})).toBe(false)
  })
})
