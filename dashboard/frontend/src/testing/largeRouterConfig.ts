/**
 * A synthetic router config at fleet scale, for tests and local screenshots: many recipes, each with six signals in
 * four families, eight projections, six decisions and five models, and long names among them. Every name is made up;
 * the same options always build the same config.
 *
 * Self-contained on purpose: `scripts/write-large-config-fixture.mjs` imports it with Node's type stripping.
 */

export interface LargeConfigOptions {
  recipes?: number
  /** Every n-th recipe has no public entrypoint. */
  unexposedEvery?: number
  providerModels?: number
}

export interface LargeRouterConfig {
  version: string
  listeners: Array<Record<string, unknown>>
  providers: { defaults: Record<string, unknown>; models: Array<Record<string, unknown>> }
  entrypoints: Array<{ model_names: string[]; recipe: string; default?: boolean }>
  recipes: Array<
    { name: string; description: string; strategy: string; routing?: never } & Record<
      string,
      unknown
    >
  >
  global: Record<string, unknown>
}

const TEAMS = [
  'atlas',
  'borealis',
  'cobalt',
  'delta',
  'ember',
  'fjord',
  'garnet',
  'harbor',
  'indigo',
  'juniper',
  'kepler',
  'lumen',
  'meridian',
  'nova',
  'onyx',
  'polar',
  'quartz',
  'raven',
  'sierra',
  'tundra',
]
const AREAS = [
  'search',
  'support',
  'billing',
  'research',
  'analytics',
  'coding',
  'docs',
  'safety',
  'vision',
  'voice',
]
const PURPOSES = [
  'assist',
  'triage',
  'review',
  'drafting',
  'escalation',
  'summaries',
  'agents',
  'lookup',
]
const VENDORS = ['examplelabs', 'northwind', 'contoso', 'fabrikam', 'tailspin', 'adventureworks']
const FAMILIES = ['atlas', 'nimbus', 'cirrus', 'stratus', 'zephyr', 'aurora', 'helios', 'vortex']
const SIZES = ['mini', 'flash', 'pro', 'max', 'ultra', 'reasoning-preview']

/** A small deterministic generator, so a fixture never changes between runs. */
function random(seed: number) {
  let state = seed >>> 0
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0
    return state / 0x100000000
  }
}

function hash(index: number) {
  return ((index * 2654435761) >>> 0).toString(36).slice(0, 6).padStart(6, '0')
}

/** Model names with the shapes real catalogs have: vendor prefixes, dots, versions and a few very long ones. */
export function syntheticModelNames(count: number): string[] {
  return Array.from({ length: count }, (_, index) => {
    const vendor = VENDORS[index % VENDORS.length]
    const family = FAMILIES[Math.floor(index / VENDORS.length) % FAMILIES.length]
    const size = SIZES[index % SIZES.length]
    const version = `${3 + (index % 3)}.${index % 10}`
    const long = index % 11 === 0 ? '-extended-context-instruct-2026-preview' : ''
    return `${vendor}/${family}-${version}-${size}${long}`
  })
}

/** Recipe names: team-area-purpose with a version, a hash for revisions, and every 9th one far longer than usual. */
export function syntheticRecipeName(index: number): string {
  const team = TEAMS[index % TEAMS.length]
  const area = AREAS[Math.floor(index / TEAMS.length) % AREAS.length]
  const purpose = PURPOSES[Math.floor(index / (TEAMS.length * AREAS.length)) % PURPOSES.length]
  const version = 1 + (index % 7)
  const base = `${team}-${area}-${purpose}-v${version}-${hash(index)}`
  return index % 9 === 0 ? `${base}-canary-rollout-shadow-traffic-eu-west-2026q4` : base
}

export function buildLargeRouterConfig(options: LargeConfigOptions = {}): LargeRouterConfig {
  const recipeCount = options.recipes ?? 640
  const unexposedEvery = options.unexposedEvery ?? 7
  const models = syntheticModelNames(options.providerModels ?? 48)
  const next = random(20261204)
  const pick = <T>(list: T[]) => list[Math.floor(next() * list.length)]

  const recipes = Array.from({ length: recipeCount }, (_, index) => {
    const name = syntheticRecipeName(index)
    const pool = Array.from(
      { length: 5 },
      (_, slot) => models[(index * 5 + slot * 7) % models.length],
    )
    const longDecision = index % 5 === 0
    return {
      name,
      description: `Synthetic recipe ${index + 1} for the ${name.split('-').slice(0, 3).join(' ')} workload.`,
      strategy: 'priority',
      signals: {
        keywords: [
          {
            name: 'code_terms',
            operator: 'OR',
            keywords: ['function', 'stack trace', 'refactor'],
            case_sensitive: false,
          },
          {
            name:
              index % 3 === 0
                ? 'urgent_customer_escalation_terms_requiring_human_review'
                : 'urgent_terms',
            operator: 'OR',
            keywords: ['urgent', 'asap', 'outage'],
            case_sensitive: false,
          },
        ],
        context: [{ name: 'long_context', min_tokens: '24K', max_tokens: '1M' }],
        input_modality: [
          { name: 'has_images', description: 'The request carries an image.', modality: 'image' },
        ],
        systemone: [
          {
            name: 'needs_planning',
            description: 'The request asks for a plan or a design.',
            question: {
              type: 'noul',
              instructions: 'Does the request ask for a plan, a design or an architecture?',
            },
            predicate: { gte: 0.5 },
          },
          {
            name: 'asks_review',
            description: 'The request asks for a review or a judgement.',
            question: {
              type: 'noul',
              instructions: 'Does the request ask to review or judge existing work?',
            },
            predicate: { gte: 0.5 },
          },
        ],
      },
      projections: {
        partitions: [
          {
            name: 'work_kind',
            semantics: 'exclusive',
            temperature: 0.3,
            members: ['needs_planning', 'asks_review'],
            default: 'needs_planning',
          },
          {
            name: 'modality',
            semantics: 'exclusive',
            temperature: 0.3,
            members: ['has_images'],
            default: 'has_images',
          },
        ],
        scores: [
          {
            name: 'difficulty',
            method: 'weighted_sum',
            inputs: [
              {
                type: 'systemone',
                name: 'needs_planning',
                weight: 0.4,
                value_source: 'confidence',
              },
              { type: 'context', name: 'long_context', weight: 0.3 },
              { type: 'keyword', name: 'code_terms', weight: 0.2 },
            ],
          },
          {
            name: 'urgency',
            method: 'weighted_sum',
            inputs: [{ type: 'keyword', name: 'urgent_terms', weight: 1 }],
          },
          {
            name: 'review_weight',
            method: 'weighted_sum',
            inputs: [{ type: 'systemone', name: 'asks_review', weight: 1 }],
          },
        ],
        mappings: [
          {
            name: 'difficulty_band',
            source: 'difficulty',
            method: 'threshold_bands',
            outputs: [
              { name: 'band_easy', lte: 0.3 },
              { name: 'band_medium', gt: 0.3, lt: 0.6 },
              { name: 'band_hard', gte: 0.6 },
            ],
          },
          {
            name: 'urgency_band',
            source: 'urgency',
            method: 'threshold_bands',
            outputs: [{ name: 'urgent', gte: 0.5 }],
          },
          {
            name: 'review_band',
            source: 'review_weight',
            method: 'threshold_bands',
            outputs: [{ name: 'review_needed', gte: 0.5 }],
          },
        ],
      },
      decisions: [
        {
          name: longDecision
            ? 'hard_planning_and_architecture_for_multi_service_changes'
            : 'plan_hard',
          description: 'Hard planning goes to the strongest model.',
          priority: 200,
          rules: {
            operator: 'AND',
            conditions: [
              { type: 'systemone', name: 'needs_planning' },
              { type: 'projection', name: 'band_hard' },
            ],
          },
          modelRefs: [{ model: pool[0] }, { model: pool[1] }],
          algorithm: { type: 'static' },
        },
        {
          name: 'review',
          description: 'Reviews and judgement.',
          priority: 180,
          rules: {
            operator: 'OR',
            conditions: [
              { type: 'systemone', name: 'asks_review' },
              { type: 'projection', name: 'review_needed' },
            ],
          },
          modelRefs: [{ model: pool[1] }],
          algorithm: { type: 'static' },
        },
        {
          name: 'urgent',
          description: 'Urgent requests skip the queue.',
          priority: 150,
          rules: {
            operator: 'AND',
            conditions: [
              { type: 'projection', name: 'urgent' },
              { type: 'keyword', name: 'urgent_terms' },
            ],
          },
          modelRefs: [{ model: pool[2] }],
          algorithm: { type: 'static' },
        },
        {
          name: 'pictures',
          description: 'Requests with pictures go to a vision model.',
          priority: 120,
          rules: { operator: 'AND', conditions: [{ type: 'input_modality', name: 'has_images' }] },
          modelRefs: [{ model: pool[3] }],
          algorithm: { type: 'static' },
        },
        {
          name: 'long_context',
          description: 'Long prompts go to a long-context model.',
          priority: 60,
          rules: {
            operator: 'AND',
            conditions: [
              { type: 'context', name: 'long_context' },
              { type: 'projection', name: 'band_medium' },
            ],
          },
          modelRefs: [{ model: pool[4] }],
          algorithm: { type: 'static' },
        },
        {
          name: 'implement',
          description: 'Everything else.',
          priority: 1,
          rules: { operator: 'AND', conditions: [] },
          modelRefs: [{ model: pick(pool) }],
          algorithm: { type: 'static' },
        },
      ],
    }
  })

  const entrypoints = recipes
    .filter((_, index) => (index + 1) % unexposedEvery !== 0)
    .map((recipe, index) => ({
      model_names: [`synthetic/${recipe.name}`],
      recipe: recipe.name,
      ...(index === 0 ? { default: true } : {}),
    }))

  return {
    version: 'v0.5',
    listeners: [{ name: 'http-8899', address: '0.0.0.0', port: 8899, timeout: '600s' }],
    providers: {
      defaults: { model: models[0] },
      models: models.map((name, index) => ({
        name,
        provider_model_id: name,
        api_format: 'openai',
        backend_refs: [
          {
            name: `backend-${index % 4}`,
            endpoint: `vllm-${index % 4}:8000`,
            protocol: 'http',
            provider: 'vllm',
            weight: 1,
          },
        ],
        context_window_size: index % 3 === 0 ? 1_048_576 : 262_144,
        pricing: {
          currency: 'USD',
          prompt_per_1m: Math.round((0.1 + (index % 9) * 0.6) * 100) / 100,
          completion_per_1m: Math.round((0.4 + (index % 9) * 2.4) * 100) / 100,
        },
        description: `Synthetic model ${index + 1}.`,
      })),
    },
    entrypoints,
    recipes: recipes as LargeRouterConfig['recipes'],
    global: {
      router: { allow_lossy_translation: ['messages[].role'] },
      stores: { response_cache: { backend_type: 'memory' } },
    },
  }
}

/** Totals of a built config, for assertions. */
export function largeConfigTotals(config: LargeRouterConfig) {
  let decisions = 0
  for (const recipe of config.recipes) decisions += (recipe.decisions as unknown[]).length
  return {
    recipes: config.recipes.length,
    decisions,
    entrypoints: config.entrypoints.length,
    models: config.providers.models.length,
  }
}
