import { modelProviderCatalog, type ModelProviderPreset } from './modelProviderCatalog'

// The setup wizard offers a short onboarding subset: a self-hosted runtime,
// the common hosted APIs and any OpenAI-compatible endpoint. The IDs are the
// only local UX choice; all provider facts come from the generated catalog
// projection shared with Add Model and Model Hub.
export const SETUP_PROVIDER_IDS = [
  'vllm',
  'openai',
  'anthropic',
  'deepseek',
  'gemini',
  'dashscope',
  'openrouter',
  'ollama',
  'nvidia-nim',
  'openai-compatible',
] as const

export type ProviderKind = (typeof SETUP_PROVIDER_IDS)[number]

export interface SetupProviderOption {
  id: ProviderKind
  label: string
  /** The ProviderLogo key of the provider's brand. */
  logo: string
  description: string
  placeholder: string
  initialBaseUrl: string
  apiFormat: Exclude<
    ModelProviderPreset['apiFormat'],
    'images' | 'speech' | 'embeddings' | 'systemone'
  >
  supportTier: ModelProviderPreset['supportTier']
}

export const DEFAULT_SETUP_RUNTIME_BASE_URL = 'vllm:8000'
export const DEFAULT_SETUP_OLLAMA_BASE_URL = 'host.docker.internal:11434'
const DEFAULT_COMPATIBLE_PLACEHOLDER = 'https://api.example.com/v1'
// Catalog providers whose brand mark is filed under another name.
const LOGO_KEYS: Partial<Record<ProviderKind, string>> = {
  dashscope: 'qwen',
  'nvidia-nim': 'nvidia',
  'openai-compatible': 'openai',
}

function requireCatalogProvider(id: ProviderKind): ModelProviderPreset {
  const provider = modelProviderCatalog.find((candidate) => candidate.id === id)
  if (!provider) {
    throw new Error(`Setup provider ${id} is missing from the generated catalog.`)
  }
  return provider
}

function projectSetupProvider(id: ProviderKind): SetupProviderOption {
  const provider = requireCatalogProvider(id)
  if (
    provider.apiFormat === 'images' ||
    provider.apiFormat === 'speech' ||
    provider.apiFormat === 'embeddings' ||
    provider.apiFormat === 'systemone'
  ) {
    throw new Error('Chat setup requires a Chat provider.')
  }
  // These addresses are defaults for the local vllm-sr container stack.
  const runtimeBaseUrl =
    provider.supportTier === 'runtime'
      ? id === 'ollama'
        ? DEFAULT_SETUP_OLLAMA_BASE_URL
        : DEFAULT_SETUP_RUNTIME_BASE_URL
      : ''
  const initialBaseUrl = provider.baseUrl || runtimeBaseUrl

  return {
    id,
    label: provider.name,
    logo: LOGO_KEYS[id] ?? id,
    description: provider.description,
    placeholder: initialBaseUrl || DEFAULT_COMPATIBLE_PLACEHOLDER,
    initialBaseUrl,
    apiFormat: provider.apiFormat,
    supportTier: provider.supportTier,
  }
}

export const SETUP_PROVIDER_OPTIONS: readonly SetupProviderOption[] =
  SETUP_PROVIDER_IDS.map(projectSetupProvider)

export const DEFAULT_SETUP_PROVIDER_ID: ProviderKind = SETUP_PROVIDER_IDS[0]

export function getSetupProviderOption(id: ProviderKind): SetupProviderOption {
  const provider = SETUP_PROVIDER_OPTIONS.find((candidate) => candidate.id === id)
  if (!provider) {
    throw new Error(`Unsupported setup provider: ${id}`)
  }
  return provider
}

export function isSetupRuntimeProvider(id: ProviderKind): boolean {
  return getSetupProviderOption(id).supportTier === 'runtime'
}
