// The harness and vendor marks of the routing-memory page, inlined from
// @lobehub/icons-static-svg (MIT; public/THIRD-PARTY-NOTICES.txt) so they draw
// inside the charts and export with them. Paths and colours are the package's
// own; the trademarks belong to their owners and only identify their products.
import anthropicSvg from '@lobehub/icons-static-svg/icons/anthropic.svg?raw'
import antigravitySvg from '@lobehub/icons-static-svg/icons/antigravity.svg?raw'
import claudeSvg from '@lobehub/icons-static-svg/icons/claude-color.svg?raw'
import claudeCodeSvg from '@lobehub/icons-static-svg/icons/claudecode-color.svg?raw'
import codexSvg from '@lobehub/icons-static-svg/icons/codex-color.svg?raw'
import deepSeekSvg from '@lobehub/icons-static-svg/icons/deepseek-color.svg?raw'
import geminiSvg from '@lobehub/icons-static-svg/icons/gemini-color.svg?raw'
import gemmaSvg from '@lobehub/icons-static-svg/icons/gemma-color.svg?raw'
import githubCopilotSvg from '@lobehub/icons-static-svg/icons/githubcopilot.svg?raw'
import kimiSvg from '@lobehub/icons-static-svg/icons/kimi-color.svg?raw'
import moonshotSvg from '@lobehub/icons-static-svg/icons/moonshot.svg?raw'
import openAiSvg from '@lobehub/icons-static-svg/icons/openai.svg?raw'
import openClawSvg from '@lobehub/icons-static-svg/icons/openclaw-color.svg?raw'
import openCodeSvg from '@lobehub/icons-static-svg/icons/opencode.svg?raw'

// Pi's own mark, which LobeHub Icons lacks (assets/harness-logos/SOURCES.json).
import piSvg from '../../assets/harness-logos/pi-logo.svg?raw'
import { API_CLIENT_LABEL, harnessInfo, normalizeHarnessId } from '../../pages/insightsHarness'

export interface MarkNode {
  tag: string
  attrs: Record<string, string>
  children: MarkNode[]
}

export interface Mark {
  viewBox: string
  /** The root's paint, such as a monochrome mark's `fill="currentColor"`. */
  paint: Record<string, string>
  nodes: MarkNode[]
  /** Drawn in the current colour: pure black on light surfaces, pure white on dark ones. */
  mono: boolean
}

const TAG = /<(\/?)([a-zA-Z][\w-]*)((?:\s+[\w:-]+="[^"]*")*)\s*(\/?)>/g
const ATTR = /([\w:-]+)="([^"]*)"/g

function attributes(raw: string): Record<string, string> {
  return Object.fromEntries([...raw.matchAll(ATTR)].map(([, name, value]) => [name, value]))
}

/** An SVG file as a tree of its elements, without its title; enough for the package's marks. */
export function parseMark(svg: string): Mark {
  const root: MarkNode = { tag: '', attrs: {}, children: [] }
  const stack = [root]
  let svgAttrs: Record<string, string> = {}
  let inTitle = false
  for (const [, closing, tag, raw, selfClosing] of svg.matchAll(TAG)) {
    if (tag === 'title') {
      inTitle = !closing && !selfClosing
      continue
    }
    if (inTitle) continue
    if (tag === 'svg') {
      if (!closing) svgAttrs = attributes(raw)
      continue
    }
    if (closing) {
      if (stack.length > 1) stack.pop()
      continue
    }
    const node: MarkNode = { tag, attrs: attributes(raw), children: [] }
    stack[stack.length - 1].children.push(node)
    if (!selfClosing) stack.push(node)
  }
  const paint: Record<string, string> = {}
  if (svgAttrs.fill) paint.fill = svgAttrs.fill
  if (svgAttrs['fill-rule']) paint['fill-rule'] = svgAttrs['fill-rule']
  return {
    viewBox: svgAttrs.viewBox ?? '0 0 24 24',
    paint,
    nodes: root.children,
    mono: svgAttrs.fill === 'currentColor',
  }
}

const REACT_NAMES: Record<string, string> = {
  'clip-rule': 'clipRule',
  'fill-rule': 'fillRule',
  'stop-color': 'stopColor',
  'stop-opacity': 'stopOpacity',
}

/**
 * An element's attributes as React props. Ids and the url(#…) references to
 * them take `suffix`, so each drawn copy of a mark keeps its own gradients.
 */
export function markProps(attrs: Record<string, string>, suffix: string): Record<string, string> {
  const props: Record<string, string> = {}
  for (const [name, value] of Object.entries(attrs)) {
    if (name === 'style' || name === 'xmlns') continue
    props[REACT_NAMES[name] ?? name] =
      name === 'id'
        ? `${value}-${suffix}`
        : value.replace(/url\(#([^)]+)\)/g, (_, id: string) => `url(#${id}-${suffix})`)
  }
  return props
}

export type MarkId =
  | 'anthropic'
  | 'antigravity'
  | 'claude'
  | 'claude_code'
  | 'codex'
  | 'deepseek'
  | 'gemini'
  | 'gemma'
  | 'github_copilot'
  | 'kimi'
  | 'moonshot'
  | 'openai'
  | 'openclaw'
  | 'opencode'
  | 'pi'

export const MARKS: Record<MarkId, Mark> = {
  anthropic: parseMark(anthropicSvg),
  antigravity: parseMark(antigravitySvg),
  claude: parseMark(claudeSvg),
  claude_code: parseMark(claudeCodeSvg),
  codex: parseMark(codexSvg),
  deepseek: parseMark(deepSeekSvg),
  gemini: parseMark(geminiSvg),
  gemma: parseMark(gemmaSvg),
  github_copilot: parseMark(githubCopilotSvg),
  kimi: parseMark(kimiSvg),
  moonshot: parseMark(moonshotSvg),
  openai: parseMark(openAiSvg),
  openclaw: parseMark(openClawSvg),
  opencode: parseMark(openCodeSvg),
  pi: parseMark(piSvg),
}

/** Marks shown on a tile of their own, as their owners show them: Kimi's white letter on black. */
export const MARK_TILE: Partial<Record<MarkId, string>> = { kimi: '#000000' }

export interface Vendor {
  name: string
  product: string
  mark: MarkId
}

const VENDORS = {
  claude: { name: 'Anthropic', product: 'Claude', mark: 'claude' },
  gpt: { name: 'OpenAI', product: 'GPT', mark: 'openai' },
  gemini: { name: 'Google', product: 'Gemini', mark: 'gemini' },
  gemma: { name: 'Google', product: 'Gemma', mark: 'gemma' },
  kimi: { name: 'Moonshot AI', product: 'Kimi', mark: 'kimi' },
} as const satisfies Record<string, Vendor>

/**
 * The vendor a model's own name says it is, as Claude-Sonnet-5-5 or
 * anthropic/claude-sonnet-5.5 do; null for a name that names none.
 */
export function modelVendor(model: string): Vendor | null {
  const id = model.trim().toLowerCase()
  const slash = id.lastIndexOf('/')
  const org = slash > 0 ? id.slice(0, id.indexOf('/')) : ''
  const name = id.slice(slash + 1)
  if (org === 'anthropic' || /(^|[^a-z])claude/.test(name)) return VENDORS.claude
  if (/gemini/.test(name)) return VENDORS.gemini
  if (/gemma/.test(name)) return VENDORS.gemma
  if (org === 'moonshot' || org === 'moonshotai' || /kimi/.test(name)) return VENDORS.kimi
  if (org === 'openai' || /(^|[^a-z])(chat)?gpt/.test(name) || /^o[1-9](-|$)/.test(name))
    return VENDORS.gpt
  return null
}

export function vendorTitle(model: string): string {
  const vendor = modelVendor(model)
  return vendor ? `${vendor.product} · ${vendor.name}` : model
}

/** The display name of a session's harness; a session without one came from a plain API client. */
export function harnessName(harness: string | null | undefined): string {
  return harnessInfo(harness)?.label ?? API_CLIENT_LABEL
}

/** The letter a model or harness without a mark is badged with. */
export function monogram(name: string): string {
  const letter = name.replace(/^.*\//, '').match(/[a-z0-9]/i)
  return letter ? letter[0].toUpperCase() : '?'
}

/** The harnesses with an inline mark, by the id the Router writes. */
const HARNESS_MARKS: Record<string, MarkId> = {
  claude_code: 'claude_code',
  codex: 'codex',
  opencode: 'opencode',
  openclaw: 'openclaw',
  antigravity: 'antigravity',
  deepseek_harness: 'deepseek',
  pi: 'pi',
  copilot_cli: 'github_copilot',
}

export function harnessMark(harness: string | null | undefined): MarkId | null {
  return HARNESS_MARKS[normalizeHarnessId(harness)] ?? null
}

/**
 * Model-catalog providers that are engines an operator runs itself: the
 * catalog's `start_here` and `private_runtime` providers, less the
 * `-compatible` adapters, which speak a protocol to any endpoint. A unit test
 * keeps this list equal to the catalog's.
 */
export const ON_PREM_PROVIDERS: readonly string[] = [
  'amd-atom',
  'docker-model-runner',
  'lemonade',
  'lm-studio',
  'nvidia-riva',
  'ollama',
  'sglang',
  'triton',
  'vllm',
  'vllm-omni',
  'xinference',
]

/** Whether the configuration serves a model from an engine run on premises. */
export function isOnPrem(model: string, providers: Record<string, string>): boolean {
  const provider = providers[model]
  return provider !== undefined && ON_PREM_PROVIDERS.includes(provider)
}
