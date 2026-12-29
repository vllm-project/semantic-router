import { useMemo, useState } from 'react'
import {
  ArrowRight,
  BookOpen,
  Briefcase,
  ChevronDown,
  ChevronRight,
  CircleCheck,
  CircleSlash,
  CircuitBoard,
  Code,
  Crown,
  Dumbbell,
  ExternalLink,
  Feather,
  Gauge,
  KeyRound,
  Layers,
  LifeBuoy,
  Loader2,
  Megaphone,
  Pencil,
  Plug,
  Plus,
  Puzzle,
  RefreshCw,
  Rocket,
  Route,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  TriangleAlert,
  Workflow,
  Zap,
  type LucideIcon,
} from 'lucide-react'

import type {
  RecipeSetupConnectInfo,
  RecipeSetupConnectionRequest,
  RecipeSetupPreview,
  RecipeSetupView,
  SetupConnection,
  SetupGroup,
  SetupReadiness,
} from '../types/recipeSetup'
import {
  Alert,
  Badge,
  Button,
  CopyField,
  DetailSheet,
  DetailSheetBody,
  DetailSheetFooter,
  DetailSheetHeader,
  Input,
  Label,
  LogoMark,
  ProviderLogo,
  Segmented,
  Textarea,
  cn,
} from '../ui'
import {
  previewRecipeSetupRouting,
  refreshRecipeSetupModels,
  removeRecipeSetupConnection,
  saveRecipeSetupConnection,
  setRecipeSetupStyle,
} from '../utils/recipeSetupApi'
import { modelProviderCatalog, type ModelProviderPreset } from './modelProviderCatalog'
import {
  DECISION_STATE_LABELS,
  decisionTone,
  endpointURL,
  filterModels,
  formatNames,
  formatTokens,
  modelKeyLabel,
  modelVendor,
  nextDecisionNeedingModel,
  recommendationLabel,
  recommendedCoverage,
  recommendedVendors,
  routingReadings,
  singleModelDecisions,
  skippedPositions,
  slotLabel,
  stillMovingDecisions,
  styleProviders,
} from './recipeSetupSupport'

export type ApplyView = <T extends RecipeSetupView>(action: () => Promise<T>) => Promise<T | null>

const FIRST_PROVIDER = 'openai-compatible'

const CHAT_PROVIDERS: ModelProviderPreset[] = modelProviderCatalog
  .filter((provider) => ['chat_completions', 'responses', 'messages'].includes(provider.apiFormat))
  .sort((a, b) => Number(b.id === FIRST_PROVIDER) - Number(a.id === FIRST_PROVIDER))

const providerName = (id: string) =>
  CHAT_PROVIDERS.find((provider) => provider.id === id)?.name ?? id

/** A provider's mark as the catalog presents it, else its monogram. */
export function SourceLogo({
  provider,
  size,
  framed = false,
}: {
  provider: string
  size: number
  framed?: boolean
}) {
  const preset = CHAT_PROVIDERS.find((candidate) => candidate.id === provider)
  return (
    <ProviderLogo
      provider={provider}
      src={preset?.icon}
      monochrome={preset?.monochrome}
      monogram={preset?.monogram}
      size={size}
      framed={framed}
    />
  )
}

const RUNTIME_BASE_URLS: Record<string, string> = {
  vllm: 'http://host.docker.internal:8000/v1',
  ollama: 'http://host.docker.internal:11434',
  sglang: 'http://host.docker.internal:30000/v1',
}

function Fact({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="mt-0.5 truncate text-sm font-medium">{children}</dd>
    </div>
  )
}

// The recipes site's icons for the recipes and levels (recipes/site/src/components/icons.js).
const RECIPE_ICONS: Record<string, LucideIcon> = {
  'software-engineering': Code,
  'hardware-engineering': CircuitBoard,
  research: BookOpen,
  business: Briefcase,
  'information-technology': LifeBuoy,
  operations: Workflow,
  'sales-marketing': Megaphone,
  solutions: Puzzle,
  'hybrid-ai': ShieldCheck,
  'private-assistant': ShieldCheck,
}
const LEVEL_ICONS: Record<string, LucideIcon> = {
  free: Feather,
  fast: Zap,
  general: Gauge,
  strong: Dumbbell,
  max: Crown,
}

const SETUP_STEPS: Array<[LucideIcon, string, string]> = [
  [Plug, 'Connect your sources', 'Any provider or endpoint the Router speaks. Keys stay here.'],
  [
    Layers,
    'Keep or replace models',
    "Each level starts with the style's recommendation, tested with a real call.",
  ],
  [Rocket, 'Activate', 'Every decision needs one live model; then the Router serves the recipe.'],
]

/** The levels as steps of a ladder, each with its first recommendation's vendor. */
function LevelLadder({ levels }: { levels: SetupGroup[] }) {
  return (
    <figure className="min-w-0" data-testid="recipe-setup-ladder">
      <figcaption className="text-xs text-muted-foreground">
        Levels, from the cheapest to the strongest
      </figcaption>
      <ol className="mt-2 flex items-end gap-1.5">
        {levels.map((level, index) => {
          const Icon = LEVEL_ICONS[level.id] ?? Gauge
          const first = level.positions[0]
          const vendor = first?.model ? modelVendor(first.model) : null
          return (
            <li
              key={level.id}
              className="flex min-w-0 flex-1 flex-col items-center gap-1.5"
              title={first?.display_name ?? first?.model}
            >
              {vendor ? <ProviderLogo provider={vendor.logo} size={16} /> : null}
              <span
                className="w-full rounded-t-md border-t-2 border-primary bg-gradient-to-t from-primary/5 to-primary/20"
                style={{ height: 14 + index * 12 }}
              />
              <span className="flex max-w-full items-center gap-1 truncate text-[11px] font-medium">
                <Icon className="size-3 shrink-0 text-muted-foreground" aria-hidden="true" />
                {level.title}
              </span>
            </li>
          )
        })}
      </ol>
    </figure>
  )
}

export function RecipeSetupOverviewPanel({
  view,
  apply,
}: {
  view: RecipeSetupView
  apply: ApplyView
}) {
  const { document, selection, readiness } = view
  const levels = document.groups.filter((group) => group.kind === 'level')
  const vendors = recommendedVendors(document)
  const RecipeIcon = RECIPE_ICONS[document.recipe.id] ?? Route
  return (
    <div className="flex flex-col gap-5">
      <div className="rounded-xl border border-border bg-surface p-5">
        <div className="flex items-start gap-3.5">
          <span className="grid size-11 shrink-0 place-items-center rounded-xl border border-primary/20 bg-primary-soft text-primary">
            <RecipeIcon className="size-5" aria-hidden="true" />
          </span>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-base font-semibold">{document.recipe.title}</h3>
              <Badge tone="brand">{document.recipe.version}</Badge>
            </div>
            <p className="mt-1 max-w-2xl text-sm text-muted-foreground">
              {document.recipe.summary}
            </p>
          </div>
        </div>
        <div className="mt-5 grid gap-5 border-t border-border pt-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <dl className="grid grid-cols-2 content-start gap-4">
            <Fact label="Decision model">
              <span className="flex items-center gap-1.5" data-testid="recipe-setup-decision-model">
                <LogoMark size={16} />
                <span className="truncate">
                  {selection.decision_model.replace(/^vllm-sr\//, '')}
                </span>
              </span>
            </Fact>
            <Fact label="Platform">
              {selection.platform === 'cpu' ? 'CPU' : selection.platform || 'auto'}
              {selection.hardware ? ` · ${selection.hardware}` : ''}
            </Fact>
            <Fact label="Recommended vendors">
              <span className="flex items-center gap-1" data-testid="recipe-setup-vendors">
                {vendors.map((vendor) => (
                  <span key={vendor.name} title={vendor.name} className="inline-flex">
                    <ProviderLogo provider={vendor.logo} size={18} />
                  </span>
                ))}
              </span>
            </Fact>
            <Fact label="Decisions">
              {readiness.total} call a model
              {readiness.exempt ? ` · ${readiness.exempt} block` : ''}
            </Fact>
          </dl>
          <LevelLadder levels={levels} />
        </div>
      </div>

      <div>
        <Label className="text-sm font-medium">Recommended models</Label>
        <p className="mb-2 mt-0.5 text-xs text-muted-foreground">
          A style only preselects models for each level; you can replace any of them. Switching
          keeps what you bound.
        </p>
        <Segmented
          aria-label="Recommendation style"
          value={view.style}
          onValueChange={(style) => void apply(() => setRecipeSetupStyle(style))}
          options={document.styles.map((style) => ({ value: style.id, label: style.title }))}
        />
        <p className="mt-2 text-xs text-muted-foreground">
          {document.styles.find((style) => style.id === view.style)?.summary}{' '}
          {vendors.length
            ? `Models from ${formatNames(
                vendors.map((vendor) => vendor.name),
                6,
              )}.`
            : ''}
        </p>
      </div>

      <ol className="grid gap-3 sm:grid-cols-3">
        {SETUP_STEPS.map(([Icon, title, text], index) => (
          <li key={title} className="rounded-xl border border-border p-4">
            <span className="flex items-center gap-2">
              <span className="grid size-6 place-items-center rounded-md bg-primary-soft text-xs font-semibold text-primary">
                {index + 1}
              </span>
              <Icon className="size-4 text-muted-foreground" aria-hidden="true" />
            </span>
            <p className="mt-2 text-sm font-medium">{title}</p>
            <p className="mt-1 text-xs text-muted-foreground">{text}</p>
          </li>
        ))}
      </ol>

      {selection.link ? (
        <p className="text-xs text-muted-foreground">Started from {selection.link}</p>
      ) : null}
    </div>
  )
}

export function RecipeSetupConnectionsPanel({
  view,
  apply,
  test,
  testing,
  onModels,
}: {
  view: RecipeSetupView
  apply: ApplyView
  test: (slots?: string[]) => Promise<void>
  testing: string[] | null
  onModels: () => void
}) {
  const [editing, setEditing] = useState<{
    connection?: SetupConnection
    provider?: string
  } | null>(null)
  const [notice, setNotice] = useState<{
    text: string
    tone: 'success' | 'warning'
    title: string
    replace: boolean
  } | null>(null)
  const recommended = styleProviders(view.document)

  const saved = async (request: RecipeSetupConnectionRequest) => {
    const response = await apply(() => saveRecipeSetupConnection(request))
    if (!response) return false
    const bound = response.auto_bound ?? []
    const connection = response.connections.find(
      (candidate) => candidate.id === response.connection,
    )
    const listed = connection?.models?.length ?? 0
    const coverage = connection
      ? recommendedCoverage(response.document, connection)
      : { served: 0, total: 0 }
    const missing = coverage.total - coverage.served
    const refused = connection?.list_error
    const parts = [
      listed
        ? `${request.name} lists ${listed} model${listed === 1 ? '' : 's'}, ${coverage.served ? `${coverage.served} of the ${coverage.total} recommended` : `none of the ${coverage.total} recommended`}.`
        : refused
          ? `Saved ${request.name}, but it lists no models: ${refused}`
          : `Saved ${request.name}. It lists no models, so enter a model's ID when you bind it.`,
    ]
    if (bound.length)
      parts.push(
        `Bound ${bound.length} recommended position${bound.length === 1 ? '' : 's'} to it; testing them now.`,
      )
    if (listed && missing)
      parts.push(`Replace the ${missing} it doesn't list with models it lists on the Models step.`)
    setNotice({
      text: parts.join(' '),
      tone: refused || (listed && missing) ? 'warning' : 'success',
      title: refused
        ? 'Connection saved, but it lists no models'
        : listed && missing
          ? 'Connection saved: some models need replacing'
          : 'Connection saved',
      replace: Boolean(listed && missing),
    })
    if (bound.length) void test(bound)
    return true
  }

  return (
    <div className="flex flex-col gap-6">
      {notice ? (
        <div data-testid="recipe-setup-connection-notice">
          <Alert tone={notice.tone} title={notice.title}>
            {notice.text}
            {testing ? ' Testing…' : ''}
            {notice.replace ? (
              <div className="mt-2">
                <Button size="sm" variant="outline" onClick={onModels}>
                  Replace them on Models
                  <ArrowRight />
                </Button>
              </div>
            ) : null}
          </Alert>
        </div>
      ) : null}
      <section>
        <h3 className="text-sm font-medium">Recommended for this style</h3>
        <div className="mt-2 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {recommended.map(({ provider, positions }) => {
            const connected = view.connections.some(
              (connection) => connection.provider === provider,
            )
            return (
              <div
                key={provider}
                className="flex items-center gap-3 rounded-xl border border-border p-3.5"
              >
                <SourceLogo provider={provider} size={28} framed />
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-medium">{providerName(provider)}</p>
                  <p className="text-xs text-muted-foreground">
                    recommended for {positions} position{positions === 1 ? '' : 's'}
                  </p>
                </div>
                {connected ? (
                  <Badge tone="success">
                    <CircleCheck />
                    Connected
                  </Badge>
                ) : (
                  <Button size="sm" variant="outline" onClick={() => setEditing({ provider })}>
                    Connect
                  </Button>
                )}
              </div>
            )
          })}
        </div>
      </section>

      <section>
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-medium">Your connections</h3>
          <Button
            size="sm"
            onClick={() => setEditing({})}
            data-testid="recipe-setup-add-connection"
          >
            <Plus />
            Add a source
          </Button>
        </div>
        {view.connections.length === 0 ? (
          <p className="mt-2 rounded-xl border border-dashed border-border p-6 text-center text-sm text-muted-foreground">
            No source yet. Connect one of the providers above, or any of the {CHAT_PROVIDERS.length}{' '}
            the Router speaks: OpenAI-compatible gateways, vLLM and Ollama included.
          </p>
        ) : (
          <ul className="mt-2 divide-y divide-border rounded-xl border border-border">
            {view.connections.map((connection) => (
              <li
                key={connection.id}
                className="flex flex-wrap items-start gap-3 p-3.5"
                data-testid={`connection-${connection.id}`}
              >
                <SourceLogo provider={connection.provider} size={24} framed />
                <div className="min-w-0 flex-1">
                  <p className="flex items-center gap-2 text-sm font-medium">
                    {connection.name}
                    {connection.has_credential ? (
                      <Badge size="sm" tone="outline">
                        <KeyRound /> key stored
                      </Badge>
                    ) : null}
                  </p>
                  <p className="truncate text-xs text-muted-foreground">
                    {connection.provider_name} · {connection.base_url}
                  </p>
                  {connection.list_error || !connection.models?.length ? (
                    <p className="text-xs text-warning-foreground">
                      {connection.list_error ?? 'Lists no models'}
                    </p>
                  ) : (
                    <ListedModels view={view} connection={connection} />
                  )}
                </div>
                <div className="flex gap-1">
                  <Button
                    size="icon-sm"
                    variant="ghost"
                    aria-label={`List ${connection.name}'s models again`}
                    onClick={() => void apply(() => refreshRecipeSetupModels(connection.id))}
                  >
                    <RefreshCw />
                  </Button>
                  <Button
                    size="icon-sm"
                    variant="ghost"
                    aria-label={`Edit ${connection.name}`}
                    onClick={() => setEditing({ connection })}
                  >
                    <Pencil />
                  </Button>
                  <Button
                    size="icon-sm"
                    variant="ghost"
                    aria-label={`Remove ${connection.name}`}
                    onClick={() => void apply(() => removeRecipeSetupConnection(connection.id))}
                  >
                    <Trash2 />
                  </Button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      <ConnectionSheet
        key={editing ? `${editing.connection?.id ?? 'new'}:${editing.provider ?? ''}` : 'closed'}
        open={editing !== null}
        connection={editing?.connection}
        provider={editing?.provider}
        onClose={() => setEditing(null)}
        onSave={saved}
      />
    </div>
  )
}

/** The models a source lists: how many of the recommendations it serves, then the ids, searchable. */
function ListedModels({
  view,
  connection,
}: {
  view: RecipeSetupView
  connection: SetupConnection
}) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const models = connection.models ?? []
  const visible = filterModels(models, query)
  const recommended = new Map(
    (connection.recommended ?? []).map((item) => [item.model, item.slots]),
  )
  const decision = new Set(connection.decision_models ?? [])
  const coverage = recommendedCoverage(view.document, connection)
  const notListed = connection.not_listed ?? []
  const slotName = (slot: string) => {
    const [groupId, index] = slot.split('.')
    const group = view.document.groups.find((candidate) => candidate.id === groupId)
    return group ? slotLabel(group, Number(index ?? 0)) : slot
  }
  const recommendationName = (model: string) => {
    const position = view.document.groups
      .flatMap((group) => group.positions)
      .find((candidate) => candidate.model === model)
    return recommendationLabel(position) || model
  }
  return (
    <div className="mt-1.5" data-testid={`listed-models-${connection.id}`}>
      <button
        type="button"
        className="flex items-center gap-1 text-xs font-medium text-foreground/80 hover:text-foreground"
        onClick={() => setOpen((current) => !current)}
        aria-expanded={open}
      >
        {open ? <ChevronDown className="size-3.5" /> : <ChevronRight className="size-3.5" />}
        {models.length} model{models.length === 1 ? '' : 's'} listed
        <span className="font-normal text-muted-foreground">
          · serves {coverage.served} of {coverage.total} recommended
        </span>
      </button>
      {notListed.length ? (
        <p className="mt-1 text-xs text-warning-foreground">
          Not on this source: {formatNames(notListed.map(recommendationName), 3)}. Replace them on
          the Models step.
        </p>
      ) : null}
      {open ? (
        <div className="mt-2 overflow-hidden rounded-lg border border-border">
          <label className="flex items-center gap-2 border-b border-border bg-surface-subtle/60 px-2.5">
            <Search className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
            <input
              className="h-8 w-full bg-transparent text-xs outline-none placeholder:text-subtle-foreground"
              placeholder={`Search ${models.length} models`}
              aria-label={`Search ${connection.name}'s models`}
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
          </label>
          <ul
            className="max-h-60 divide-y divide-border overflow-y-auto"
            aria-label={`${connection.name}'s models`}
          >
            {visible.map((model) => (
              <li key={model} className="flex items-center gap-2 px-2.5 py-1.5 text-xs">
                <span className="min-w-0 flex-1 truncate font-mono">{model}</span>
                {connection.model_context?.[model] ? (
                  <span className="shrink-0 tabular text-muted-foreground">
                    {formatTokens(connection.model_context[model])}
                  </span>
                ) : null}
                {recommended.has(model) ? (
                  <Badge size="sm" tone="success">
                    recommended · {formatNames((recommended.get(model) ?? []).map(slotName), 2)}
                  </Badge>
                ) : null}
                {decision.has(model) ? (
                  <Badge size="sm" tone="outline">
                    decision model · no chat
                  </Badge>
                ) : null}
              </li>
            ))}
            {visible.length === 0 ? (
              <li className="px-2.5 py-3 text-center text-xs text-muted-foreground">
                No listed model matches “{query}”.
              </li>
            ) : null}
          </ul>
        </div>
      ) : null}
    </div>
  )
}

function ConnectionSheet({
  open,
  connection,
  provider: presetProvider,
  onClose,
  onSave,
}: {
  open: boolean
  connection?: SetupConnection
  provider?: string
  onClose: () => void
  onSave: (request: RecipeSetupConnectionRequest) => Promise<boolean>
}) {
  const initialProvider = connection?.provider ?? presetProvider ?? FIRST_PROVIDER
  const [provider, setProvider] = useState(initialProvider)
  const [search, setSearch] = useState('')
  const [name, setName] = useState(
    connection?.name ?? (initialProvider ? providerName(initialProvider) : ''),
  )
  const [baseUrl, setBaseUrl] = useState(connection?.base_url ?? '')
  const [apiKey, setApiKey] = useState('')
  const [saving, setSaving] = useState(false)
  const preset = CHAT_PROVIDERS.find((candidate) => candidate.id === provider)
  const visible = useMemo(() => {
    const query = search.trim().toLowerCase()
    const matches = CHAT_PROVIDERS.filter((candidate) =>
      query
        ? `${candidate.id} ${candidate.name} ${candidate.description}`.toLowerCase().includes(query)
        : candidate.featured,
    )
    return matches.slice(0, 40)
  }, [search])
  const placeholder =
    preset?.baseUrl || RUNTIME_BASE_URLS[provider] || 'https://gateway.example.com/v1'
  const needsKey = preset?.authStrategy !== 'none' && preset?.supportTier !== 'runtime'

  const save = async () => {
    setSaving(true)
    const ok = await onSave({
      id: connection?.id,
      name: name.trim() || preset?.name || provider,
      provider,
      base_url: baseUrl.trim() || undefined,
      api_key: apiKey.trim() || undefined,
    })
    setSaving(false)
    if (ok) onClose()
  }

  return (
    <DetailSheet open={open} onOpenChange={(next) => !next && onClose()} size="md">
      <DetailSheetHeader
        icon={provider ? <SourceLogo provider={provider} size={28} framed /> : undefined}
        title={connection ? `Edit ${connection.name}` : 'Add a source'}
        description="Where a set of models is reached. The key is stored in this instance as a secret and never shown again."
      />
      <DetailSheetBody className="flex flex-col gap-4 px-5 py-4">
        {!connection ? (
          <div>
            <Label htmlFor="recipe-setup-provider-search">Provider</Label>
            <Input
              id="recipe-setup-provider-search"
              placeholder={`Search ${CHAT_PROVIDERS.length} providers: OpenAI compatible, vLLM, Ollama, Azure…`}
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              className="mt-1"
            />
            <div
              className="mt-2 grid max-h-56 grid-cols-2 gap-1.5 overflow-y-auto"
              role="listbox"
              aria-label="Providers"
            >
              {visible.map((candidate) => (
                <button
                  key={candidate.id}
                  type="button"
                  role="option"
                  aria-selected={candidate.id === provider}
                  onClick={() => {
                    setProvider(candidate.id)
                    if (!name.trim() || CHAT_PROVIDERS.some((other) => other.name === name))
                      setName(candidate.name)
                  }}
                  className={cn(
                    'flex items-center gap-2 rounded-lg border px-2.5 py-2 text-left text-sm transition-colors',
                    candidate.id === provider
                      ? 'border-primary bg-primary-soft'
                      : 'border-border hover:bg-accent/50',
                  )}
                >
                  <SourceLogo provider={candidate.id} size={18} />
                  <span className="truncate">{candidate.name}</span>
                </button>
              ))}
            </div>
          </div>
        ) : null}
        {provider ? (
          <>
            <div>
              <Label htmlFor="recipe-setup-connection-name">Name</Label>
              <Input
                id="recipe-setup-connection-name"
                value={name}
                onChange={(event) => setName(event.target.value)}
                className="mt-1"
              />
            </div>
            <div>
              <Label htmlFor="recipe-setup-connection-url">Base URL</Label>
              <Input
                id="recipe-setup-connection-url"
                value={baseUrl}
                placeholder={placeholder}
                onChange={(event) => setBaseUrl(event.target.value)}
                className="mt-1 font-mono text-[13px]"
              />
              <p className="mt-1 text-xs text-muted-foreground">
                {preset?.supportTier === 'runtime'
                  ? 'As the Router container reaches it: host.docker.internal is this machine.'
                  : preset?.baseUrl
                    ? `Leave empty for ${preset.baseUrl}. For a gateway or proxy, choose OpenAI Compatible or Anthropic Compatible.`
                    : 'The gateway’s OpenAI-style base URL, usually ending in /v1.'}
              </p>
            </div>
            <div>
              <Label htmlFor="recipe-setup-connection-key">
                {needsKey ? 'API key' : 'API key (optional)'}
              </Label>
              <Input
                id="recipe-setup-connection-key"
                type="password"
                autoComplete="off"
                value={apiKey}
                placeholder={connection?.has_credential ? 'Leave empty to keep the stored key' : ''}
                onChange={(event) => setApiKey(event.target.value)}
                className="mt-1"
              />
            </div>
          </>
        ) : null}
      </DetailSheetBody>
      <DetailSheetFooter>
        <Button variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        <Button
          onClick={() => void save()}
          disabled={!provider || saving}
          data-testid="recipe-setup-save-connection"
        >
          {saving ? <Loader2 className="animate-spin" /> : null}
          {saving ? 'Saving and listing models…' : 'Save'}
        </Button>
      </DetailSheetFooter>
    </DetailSheet>
  )
}

const EXAMPLE_PROMPTS = [
  'Plan the migration of our billing service to event sourcing, step by step.',
  'What does the regex ^\\d{3}-\\d{4}$ match?',
  'Implement a Go function that parses ISO 8601 durations, with tests.',
  "That's wrong. The test still fails; try a different approach.",
]

export function RecipeSetupRoutingPanel({ view }: { view: RecipeSetupView }) {
  const [prompt, setPrompt] = useState('')
  const [result, setResult] = useState<RecipeSetupPreview | null>(null)
  const [routing, setRouting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const route = async (text: string) => {
    if (!text.trim()) return
    setPrompt(text)
    setRouting(true)
    setError(null)
    try {
      setResult(await previewRecipeSetupRouting(text))
    } catch (cause) {
      setResult(null)
      setError(cause instanceof Error ? cause.message : 'The preview failed.')
    } finally {
      setRouting(false)
    }
  }

  const groupTitle = (id: string) =>
    view.document.groups.find((group) => group.id === id)?.title ?? id
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-2">
        <Textarea
          aria-label="Prompt to route"
          rows={3}
          placeholder="Type a prompt the way your agent would send it…"
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
        />
        <div className="flex flex-wrap items-center gap-2">
          <Button
            onClick={() => void route(prompt)}
            disabled={routing || !prompt.trim()}
            data-testid="recipe-setup-route"
          >
            {routing ? <Loader2 className="animate-spin" /> : <Route />}
            Route it
          </Button>
          <span className="text-xs text-muted-foreground">or try an example:</span>
          {EXAMPLE_PROMPTS.map((example) => (
            <button
              key={example}
              type="button"
              className="max-w-[16rem] truncate rounded-full border border-border px-2.5 py-1 text-xs hover:bg-accent/60"
              onClick={() => void route(example)}
            >
              {example}
            </button>
          ))}
        </div>
      </div>
      {error ? (
        <Alert tone="danger" title="No preview">
          {error}
        </Alert>
      ) : null}
      {result ? (
        <div
          className="rounded-xl border border-border p-4"
          data-testid="recipe-setup-route-result"
        >
          {result.error && !result.decision ? (
            <Alert tone="warning" title="The Router could not preview this prompt">
              {result.error}
            </Alert>
          ) : (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <Sparkles className="size-4 text-primary" />
                <span className="text-sm font-semibold" data-testid="recipe-setup-route-decision">
                  {result.decision}
                </span>
                {result.kind ? (
                  <Badge tone="outline">
                    {result.kind === 'moves' ? 'moves along the ladder' : result.kind}
                  </Badge>
                ) : null}
                {result.state ? (
                  <Badge
                    tone={
                      decisionTone(result.state.state) === 'success'
                        ? 'success'
                        : decisionTone(result.state.state) === 'danger'
                          ? 'danger'
                          : 'warning'
                    }
                  >
                    {DECISION_STATE_LABELS[result.state.state]}
                  </Badge>
                ) : null}
                {result.latency_ms ? (
                  <span className="text-xs text-muted-foreground">
                    {result.latency_ms} ms · no model called
                  </span>
                ) : null}
              </div>
              {result.description ? (
                <p className="mt-1 text-sm text-muted-foreground">{result.description}</p>
              ) : null}
              {result.steps?.length ? (
                <div className="mt-3">
                  <p className="text-xs font-medium text-muted-foreground">
                    {result.kind === 'moves'
                      ? 'Steps it moves along (from the session’s current step)'
                      : 'Its step'}
                  </p>
                  <ul className="mt-1 flex flex-col gap-1">
                    {result.steps.map((step, index) => {
                      const bound = result.state?.steps?.[index]
                      return (
                        <li
                          key={`${step.group}-${index}`}
                          className="flex flex-wrap items-center gap-2 text-xs"
                        >
                          <Badge tone="neutral">
                            {groupTitle(step.group)}
                            {step.effort ? ` · ${step.effort}` : ''}
                          </Badge>
                          {bound?.skipped || !bound?.models?.length ? (
                            <span className="text-muted-foreground">no live model yet</span>
                          ) : (
                            <span className="font-mono text-muted-foreground">
                              {bound.models.map(modelKeyLabel).join(', ')}
                            </span>
                          )}
                        </li>
                      )
                    })}
                  </ul>
                </div>
              ) : null}
              {result.signals.length ? (
                <div className="mt-3">
                  <p className="text-xs font-medium text-muted-foreground">
                    Readings: what the decision model and the recipe&apos;s signals read
                  </p>
                  <ul
                    className="mt-1 flex flex-wrap gap-1.5"
                    data-testid="recipe-setup-route-readings"
                  >
                    {routingReadings(result.signals).map((reading) => (
                      <li key={reading.label}>
                        <Badge tone={reading.model ? 'brand' : 'outline'}>
                          {reading.label}
                          {reading.confidence !== undefined ? (
                            <span className="tabular opacity-70">
                              {reading.confidence.toFixed(2)}
                            </span>
                          ) : null}
                        </Badge>
                      </li>
                    ))}
                  </ul>
                </div>
              ) : null}
              <div className="mt-3">
                <p className="text-xs font-medium text-muted-foreground">
                  Why: the conditions it matched
                </p>
                <ul className="mt-1 flex flex-wrap gap-1.5">
                  {(result.why ?? []).map((condition) => (
                    <li key={condition}>
                      <Badge tone="info">{condition}</Badge>
                    </li>
                  ))}
                </ul>
              </div>
            </>
          )}
        </div>
      ) : null}
    </div>
  )
}

export function RecipeSetupActivatePanel({
  view,
  refusal,
  activating,
  onFix,
}: {
  view: RecipeSetupView
  refusal: SetupReadiness | null
  activating: boolean
  onFix: (groupId: string) => void
}) {
  const readiness = refusal ?? view.readiness
  const blocking = readiness.decisions.filter(
    (decision) => decision.state !== 'ready' && decision.state !== 'exempt',
  )
  const skipped = skippedPositions({ document: view.document, readiness })
  const single = singleModelDecisions(readiness)
  const stillMoving = stillMovingDecisions({ document: view.document, readiness })
  const firstGroupOf = (name: string) =>
    view.document.decisions.find((decision) => decision.name === name)?.steps[0]?.group
  const groupTitle = (id: string) =>
    view.document.groups.find((group) => group.id === id)?.title ?? id
  return (
    <div className="flex flex-col gap-4">
      <div
        className={cn(
          'flex items-center gap-3 rounded-xl border p-4',
          readiness.can_activate
            ? 'border-success/40 bg-success-soft/40'
            : 'border-warning/40 bg-warning-soft/40',
        )}
      >
        {readiness.can_activate ? (
          <CircleCheck className="size-5 text-success" />
        ) : (
          <TriangleAlert className="size-5 text-warning-foreground" />
        )}
        <div>
          <p className="text-sm font-medium" data-testid="recipe-setup-readiness">
            {readiness.ready} of {readiness.total} decisions have a live model
            {readiness.exempt ? ` · ${readiness.exempt} block requests and need none` : ''}
          </p>
          <p className="text-xs text-muted-foreground">
            {readiness.can_activate
              ? 'Activating retests every bound model, writes the config with keys as references, and hot-reloads the Router.'
              : readiness.blocker && !blocking.length
                ? readiness.blocker
                : 'Every decision that calls a model needs one that answers its test call.'}
          </p>
        </div>
      </div>
      {readiness.name_clashes?.length ? (
        <section data-testid="recipe-setup-name-clash">
          <Alert
            tone={readiness.published?.length ? 'info' : 'danger'}
            title={
              readiness.published?.length
                ? `Published as ${readiness.published.join(' and ')}`
                : 'No name is left to publish the recipe under'
            }
          >
            {readiness.name_clashes.map((clash) => (
              <span key={clash.name} className="block">
                {view.connections.find((connection) => connection.id === clash.connection)?.name ??
                  clash.connection}{' '}
                serves a model called <code>{clash.model}</code>, so the Router can&apos;t also
                publish this recipe as <code>{clash.name}</code>: a request for that name would be
                ambiguous.
              </span>
            ))}
            {readiness.published?.length ? (
              <span className="mt-1 block">
                Agents connect with <code>{readiness.published[0]}</code>; the connect commands use
                it. To keep <code>{readiness.name_clashes[0].name}</code> for the recipe, bind other
                models instead.
              </span>
            ) : null}
          </Alert>
        </section>
      ) : null}
      {blocking.length ? (
        <section>
          <h3 className="text-sm font-medium">Still needs a model</h3>
          <ul className="mt-2 divide-y divide-border rounded-xl border border-border">
            {blocking.map((decision) => (
              <li key={decision.name} className="flex items-center gap-3 p-3">
                <Badge tone={decisionTone(decision.state) === 'danger' ? 'danger' : 'warning'}>
                  {DECISION_STATE_LABELS[decision.state]}
                </Badge>
                <span className="text-sm font-medium">{decision.name}</span>
                <span className="flex-1 truncate text-xs text-muted-foreground">
                  {decision.reason}
                </span>
                {firstGroupOf(decision.name) ? (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => onFix(firstGroupOf(decision.name) as string)}
                  >
                    Fix
                  </Button>
                ) : null}
              </li>
            ))}
          </ul>
        </section>
      ) : null}
      {skipped.length ? (
        <section>
          <h3 className="text-sm font-medium">Left out at activation</h3>
          <p className="text-xs text-muted-foreground">
            Their steps use the level's other live models, or are skipped.
          </p>
          <ul className="mt-2 grid gap-1 text-sm">
            {skipped.map((position) => (
              <li key={position.slot} className="flex items-center gap-2">
                <CircleSlash className="size-3.5 text-muted-foreground" />
                <span className="font-medium">{position.label}</span>
                <span className="text-xs text-muted-foreground">{position.reason}</span>
              </li>
            ))}
          </ul>
        </section>
      ) : null}
      {single.length ? (
        <section data-testid="recipe-setup-single-model">
          <h3 className="text-sm font-medium">One live model, no fallback</h3>
          <p className="text-xs text-muted-foreground">
            These decisions activate, but a failed call returns its error to the agent. A second
            live model on their level gives them a fallback.
            {stillMoving.length
              ? ` ${formatNames(stillMoving)} ${stillMoving.length === 1 ? 'moves' : 'move'} along the ladder; with one model on every rung, activation has ${stillMoving.length === 1 ? 'it keep' : 'them keep'} that model.`
              : ''}
          </p>
          <ul className="mt-2 divide-y divide-border rounded-xl border border-border">
            {single.map((decision) => (
              <li key={decision.name} className="flex items-center gap-3 px-3 py-2">
                <TriangleAlert className="size-3.5 text-warning-foreground" />
                <span className="text-sm font-medium">{decision.name}</span>
                <span className="flex-1 truncate text-xs text-muted-foreground">
                  on {decision.groups.map(groupTitle).join(', ')}
                </span>
                {decision.groups[0] ? (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => onFix(decision.groups[0] as string)}
                  >
                    Add a fallback
                  </Button>
                ) : null}
              </li>
            ))}
          </ul>
        </section>
      ) : null}
      {activating ? (
        <p className="flex items-center gap-2 text-sm text-muted-foreground">
          <Loader2 className="size-4 animate-spin" /> Retesting {Object.keys(view.bindings).length}{' '}
          bound positions, then activating…
        </p>
      ) : null}
      {!readiness.can_activate && nextDecisionNeedingModel(readiness.decisions) ? (
        <p className="text-xs text-muted-foreground">
          Next: {nextDecisionNeedingModel(readiness.decisions)?.name}.{' '}
          {slotHint(view, nextDecisionNeedingModel(readiness.decisions)?.name)}
        </p>
      ) : null}
    </div>
  )
}

function slotHint(view: RecipeSetupView, decisionName?: string): string {
  const decision = view.document.decisions.find((candidate) => candidate.name === decisionName)
  const step = decision?.steps[0]
  const group = view.document.groups.find((candidate) => candidate.id === step?.group)
  if (!group) return ''
  return `Bind ${slotLabel(group, 0)}${group.positions[0]?.model ? ` (recommended: ${recommendationLabel(group.positions[0])})` : ''}.`
}

export function RecipeSetupConnectPanel({
  info,
  message,
  warnings,
}: {
  info: RecipeSetupConnectInfo
  message?: string
  warnings?: Array<{ message: string }>
}) {
  const endpoint = endpointURL(info)
  return (
    <div className="flex flex-col gap-5" data-testid="recipe-setup-connect">
      <Alert tone="success" title="Your Router is live">
        {message}
      </Alert>
      {warnings?.length ? (
        <Alert tone="warning" title="Saved with notes">
          {warnings.map((warning) => warning.message).join(' ')}
        </Alert>
      ) : null}
      <div className="grid gap-3 sm:grid-cols-2">
        <div>
          <Label>Endpoint</Label>
          <CopyField value={endpoint} mono className="mt-1" />
        </div>
        <div>
          <Label>Model</Label>
          <CopyField value={info.model_names[0] ?? ''} mono className="mt-1" />
          {info.model_names.length > 1 ? (
            <p className="mt-1 text-xs text-muted-foreground">
              or {info.model_names.slice(1).join(', ')}
            </p>
          ) : null}
        </div>
      </div>
      <section>
        <h3 className="text-sm font-medium">One command</h3>
        <p className="text-xs text-muted-foreground">
          <code>vllm-sr connect</code> checks the Router, writes the harness’s settings, and undoes
          them with <code>--undo</code>.
        </p>
        <ul className="mt-2 flex flex-col gap-2">
          {info.harnesses.map((harness) => (
            <li
              key={harness.id}
              className="grid items-center gap-2 sm:grid-cols-[10rem_minmax(0,1fr)]"
            >
              {harness.docs ? (
                <a
                  className="inline-flex items-center gap-1 text-sm font-medium hover:text-primary"
                  href={harness.docs}
                  target="_blank"
                  rel="noreferrer"
                >
                  {harness.title} <ExternalLink className="size-3 text-muted-foreground" />
                </a>
              ) : (
                <span className="text-sm font-medium">{harness.title}</span>
              )}
              <CopyField value={harness.command} mono />
            </li>
          ))}
        </ul>
      </section>
    </div>
  )
}
