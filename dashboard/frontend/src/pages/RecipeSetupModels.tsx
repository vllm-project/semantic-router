import { useEffect, useMemo, useRef, useState } from 'react'
import { ChevronDown, ChevronRight, FlaskConical, Link2, Loader2, Plus, Unlink } from 'lucide-react'

import type {
  ModelFacts,
  PositionReadiness,
  RecipeSetupView,
  SetupBinding,
  SetupGroup,
  SetupRecommendation,
} from '../types/recipeSetup'
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  DetailSheet,
  DetailSheetBody,
  DetailSheetFooter,
  DetailSheetHeader,
  Input,
  Label,
  Segmented,
  cn,
} from '../ui'
import { bindRecipeSetupSlot, unbindRecipeSetupSlot } from '../utils/recipeSetupApi'
import { modelProviderCatalog } from './modelProviderCatalog'
import type { ApplyView } from './RecipeSetupPanels'
import {
  API_FORMAT_LABELS,
  DECISION_STATE_LABELS,
  POSITION_STATE_LABELS,
  bindingTest,
  capabilityFit,
  decisionTone,
  decisionsUsingGroup,
  formatNames,
  formatTokens,
  modelKeyLabel,
  nextDecisionNeedingModel,
  positionReason,
  positionTone,
  recommendationLabel,
  singleModelDecisions,
  slotLabel,
  type Fit,
  type Tone,
} from './recipeSetupSupport'

const toneToBadge = (tone: Tone) => (tone === 'neutral' ? 'outline' : tone)

function FitChip({ label, fit }: { label: string; fit: Fit }) {
  return (
    <Badge size="sm" tone={fit === 'yes' ? 'success' : fit === 'no' ? 'danger' : 'outline'}>
      {fit === 'yes' ? '✓' : fit === 'no' ? '✗' : '?'} {label}
    </Badge>
  )
}

export function RecipeSetupModelsPanel({
  view,
  apply,
  test,
  testing,
  focusGroup,
  onFocusHandled,
  onAddConnection,
}: {
  view: RecipeSetupView
  apply: ApplyView
  test: (slots?: string[]) => Promise<void>
  testing: string[] | null
  focusGroup: string | null
  onFocusHandled: () => void
  onAddConnection: () => void
}) {
  const [tab, setTab] = useState<'level' | 'decision'>('level')
  const [binding, setBinding] = useState<{ group: SetupGroup; index: number } | null>(null)
  const groupRefs = useRef<Record<string, HTMLElement | null>>({})
  const next = nextDecisionNeedingModel(view.readiness.decisions)

  const jumpToGroup = (groupId: string) => {
    setTab('level')
    window.requestAnimationFrame(() =>
      groupRefs.current[groupId]?.scrollIntoView({ behavior: 'smooth', block: 'start' }),
    )
  }
  useEffect(() => {
    if (focusGroup) {
      jumpToGroup(focusGroup)
      onFocusHandled()
    }
  }, [focusGroup, onFocusHandled])

  const boundSlots = Object.keys(view.bindings)
  const single = singleModelDecisions(view.readiness)
  const singleGroups = [...new Set(single.flatMap((decision) => decision.groups))]
  const groupTitle = (id: string) =>
    view.document.groups.find((group) => group.id === id)?.title ?? id
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <Segmented
          aria-label="Group models"
          value={tab}
          onValueChange={setTab}
          options={[
            { value: 'level', label: 'By level' },
            { value: 'decision', label: 'By decision' },
          ]}
        />
        <span className="text-sm text-muted-foreground" data-testid="recipe-setup-models-ready">
          {view.readiness.ready} of {view.readiness.total} decisions ready
        </span>
        <div className="ml-auto flex gap-2">
          {next ? (
            <Button
              size="sm"
              variant="outline"
              onClick={() => {
                const group = view.document.decisions.find(
                  (decision) => decision.name === next.name,
                )?.steps[0]?.group
                if (group) jumpToGroup(group)
              }}
            >
              Next decision that needs a model: {next.name}
            </Button>
          ) : null}
          <Button
            size="sm"
            onClick={() => void test()}
            disabled={testing !== null || boundSlots.length === 0}
            data-testid="recipe-setup-test-all"
          >
            {testing !== null && testing.length === 0 ? (
              <Loader2 className="animate-spin" />
            ) : (
              <FlaskConical />
            )}
            Test all bound
          </Button>
        </div>
      </div>
      {view.connections.length === 0 ? (
        <div className="flex items-center justify-between rounded-xl border border-dashed border-border p-4 text-sm text-muted-foreground">
          No source is connected yet, so every position shows its recommendation unbound.
          <Button size="sm" variant="outline" onClick={onAddConnection}>
            <Plus />
            Connect a source
          </Button>
        </div>
      ) : null}
      {single.length ? (
        <div data-testid="recipe-setup-single-model-warning">
          <Alert
            tone="warning"
            title={`${single.length} ${single.length === 1 ? 'decision has' : 'decisions have'} one live model and no fallback`}
          >
            {formatNames(single.map((decision) => decision.name))} can activate, but a failed call
            returns its error to the agent. A second live model on the level gives a fallback.
            <div className="mt-2 flex flex-wrap gap-2">
              {singleGroups.map((groupId) => (
                <Button
                  key={groupId}
                  size="sm"
                  variant="outline"
                  onClick={() => jumpToGroup(groupId)}
                >
                  Bind a second model to {groupTitle(groupId)}
                </Button>
              ))}
            </div>
          </Alert>
        </div>
      ) : null}

      {tab === 'level' ? (
        <div className="flex flex-col gap-4">
          {view.document.groups.map((group) => {
            const readiness = view.readiness.groups.find((candidate) => candidate.id === group.id)
            const users = decisionsUsingGroup(view.document, group.id)
            return (
              <section
                key={group.id}
                ref={(element) => {
                  groupRefs.current[group.id] = element
                }}
                className="rounded-xl border border-border"
                data-testid={`group-${group.id}`}
              >
                <header className="flex flex-wrap items-center gap-2 border-b border-border px-4 py-2.5">
                  <span className="text-sm font-semibold">{group.title}</span>
                  <Badge size="sm" tone="outline">
                    {group.kind}
                  </Badge>
                  {group.needs.tools ? (
                    <Badge size="sm" tone="neutral">
                      needs tools
                    </Badge>
                  ) : null}
                  {group.needs.image_input ? (
                    <Badge size="sm" tone="neutral">
                      needs image input
                    </Badge>
                  ) : null}
                  {group.needs.context_window ? (
                    <Badge size="sm" tone="neutral">
                      context ≥ {formatTokens(group.needs.context_window)}
                    </Badge>
                  ) : null}
                  <span className="ml-auto text-xs text-muted-foreground">
                    {readiness?.live ?? 0} live · used by {users.length} decision
                    {users.length === 1 ? '' : 's'}
                  </span>
                </header>
                <ul className="divide-y divide-border">
                  {group.positions.map((recommendation, index) => {
                    const position = readiness?.positions[index]
                    const slot = position?.slot ?? `${group.id}.${index}`
                    return (
                      <PositionRow
                        key={slot}
                        view={view}
                        group={group}
                        index={index}
                        recommendation={recommendation}
                        position={position}
                        testing={
                          testing !== null && (testing.length === 0 || testing.includes(slot))
                        }
                        onBind={() => setBinding({ group, index })}
                        onTest={() => void test([slot])}
                        onUnbind={() => void apply(() => unbindRecipeSetupSlot(slot))}
                      />
                    )
                  })}
                </ul>
              </section>
            )
          })}
        </div>
      ) : (
        <DecisionList view={view} onFix={jumpToGroup} />
      )}

      {binding ? (
        <BindSheet
          key={`${binding.group.id}.${binding.index}`}
          view={view}
          group={binding.group}
          index={binding.index}
          onClose={() => setBinding(null)}
          onBind={async (request) => {
            const next = await apply(() => bindRecipeSetupSlot(request))
            if (!next) return false
            setBinding(null)
            void test([request.slot])
            return true
          }}
        />
      ) : null}
    </div>
  )
}

function PositionRow({
  view,
  group,
  index,
  recommendation,
  position,
  testing,
  onBind,
  onTest,
  onUnbind,
}: {
  view: RecipeSetupView
  group: SetupGroup
  index: number
  recommendation: SetupRecommendation
  position?: PositionReadiness
  testing: boolean
  onBind: () => void
  onTest: () => void
  onUnbind: () => void
}) {
  const binding: SetupBinding | undefined =
    position?.binding ?? view.bindings[`${group.id}.${index}`]
  const test = bindingTest(view, binding)
  // A failed reply ends the test before its tool and image calls.
  const untested = Boolean(test && !test.reply.ok)
  const connection = view.connections.find((candidate) => candidate.id === binding?.connection)
  const state = position?.state ?? 'unbound'
  const facts: ModelFacts | undefined = binding?.facts ?? recommendation.facts
  return (
    <li
      className="grid gap-2 px-4 py-3 md:grid-cols-[13rem_minmax(0,1fr)_auto] md:items-center"
      data-testid={`slot-${group.id}.${index}`}
    >
      <div className="min-w-0">
        <p className="text-sm font-medium">{slotLabel(group, index)}</p>
        <p className="truncate text-xs text-muted-foreground">
          {recommendation.model
            ? `Recommended: ${recommendationLabel(recommendation)}`
            : "Optional: uses the level's earlier models"}
        </p>
      </div>
      <div className="min-w-0">
        {binding ? (
          <p className="flex flex-wrap items-center gap-1.5 text-sm">
            <Link2 className="size-3.5 text-muted-foreground" />
            <span className="font-medium">{connection?.name ?? binding.connection}</span>
            <span className="truncate font-mono text-xs text-muted-foreground">
              {binding.model}
            </span>
          </p>
        ) : (
          <p className="text-sm text-muted-foreground">
            {recommendation.serve?.hf_id
              ? `Serve ${recommendation.serve.hf_id}, or bind any model`
              : 'Bind a model from a source'}
          </p>
        )}
        <div className="mt-1 flex flex-wrap items-center gap-1">
          <Badge size="sm" tone={toneToBadge(positionTone(state))} data-testid="slot-state">
            {POSITION_STATE_LABELS[state]}
          </Badge>
          {binding ? (
            <>
              {group.needs.tools ? (
                <FitChip
                  label="tools"
                  fit={untested ? 'unknown' : capabilityFit(facts, 'tools', test?.tools)}
                />
              ) : null}
              {group.needs.image_input ? (
                <FitChip
                  label="images"
                  fit={untested ? 'unknown' : capabilityFit(facts, 'vision', test?.image)}
                />
              ) : null}
              <Badge size="sm" tone={facts?.context_window_size ? 'outline' : 'danger'}>
                ctx {formatTokens(facts?.context_window_size)}
              </Badge>
              <Badge size="sm" tone="outline">
                {API_FORMAT_LABELS[binding.api_format ?? ''] ?? binding.api_format}
              </Badge>
              {test?.ok ? (
                <Badge size="sm" tone="success">
                  ✓ {test.latency_ms} ms
                </Badge>
              ) : null}
            </>
          ) : null}
          {position && state !== 'live' && state !== 'unbound' ? (
            <span className="text-xs text-destructive-foreground">{positionReason(position)}</span>
          ) : null}
          {position?.warnings?.map((warning) => (
            <span key={warning} className="text-xs text-warning-foreground">
              {warning}
            </span>
          ))}
        </div>
      </div>
      <div className="flex gap-1.5 md:justify-end">
        <Button
          size="sm"
          variant={binding ? 'outline' : 'default'}
          onClick={onBind}
          disabled={view.connections.length === 0}
        >
          {binding ? 'Change' : 'Bind'}
        </Button>
        {binding ? (
          <>
            <Button
              size="sm"
              variant="ghost"
              onClick={onTest}
              disabled={testing}
              aria-label={`Test ${slotLabel(group, index)}`}
            >
              {testing ? <Loader2 className="animate-spin" /> : <FlaskConical />}
              Test
            </Button>
            <Button
              size="icon-sm"
              variant="ghost"
              onClick={onUnbind}
              aria-label={`Unbind ${slotLabel(group, index)}`}
            >
              <Unlink />
            </Button>
          </>
        ) : null}
      </div>
    </li>
  )
}

function DecisionList({
  view,
  onFix,
}: {
  view: RecipeSetupView
  onFix: (groupId: string) => void
}) {
  const [open, setOpen] = useState<Record<string, boolean>>({})
  const [onlyAttention, setOnlyAttention] = useState(false)
  const groupTitle = (id: string) =>
    view.document.groups.find((group) => group.id === id)?.title ?? id
  const readinessOf = (name: string) =>
    view.readiness.decisions.find((decision) => decision.name === name)
  const rows = view.document.decisions.filter((decision) => {
    const state = readinessOf(decision.name)?.state
    return !onlyAttention || (state !== 'ready' && state !== 'exempt')
  })
  return (
    <div className="flex flex-col gap-2">
      <label className="flex items-center gap-2 text-sm text-muted-foreground">
        <Checkbox
          checked={onlyAttention}
          onCheckedChange={(checked) => setOnlyAttention(checked === true)}
        />
        Only the decisions that still need a model
      </label>
      <ul className="divide-y divide-border rounded-xl border border-border">
        {rows.map((decision) => {
          const readiness = readinessOf(decision.name)
          const state = readiness?.state ?? 'needs_model'
          const expanded = open[decision.name]
          return (
            <li key={decision.name} data-testid={`decision-${decision.name}`}>
              <button
                type="button"
                className="flex w-full items-center gap-3 px-4 py-2.5 text-left hover:bg-accent/40"
                onClick={() => setOpen((current) => ({ ...current, [decision.name]: !expanded }))}
                aria-expanded={expanded}
              >
                {expanded ? (
                  <ChevronDown className="size-4" />
                ) : (
                  <ChevronRight className="size-4" />
                )}
                <span className="w-40 shrink-0 truncate text-sm font-medium">{decision.name}</span>
                <span className="min-w-0 flex-1 truncate text-xs text-muted-foreground">
                  {decision.description}
                </span>
                <Badge size="sm" tone="outline">
                  {decision.kind === 'moves' ? 'moves' : decision.kind}
                </Badge>
                {readiness?.single_model ? (
                  <Badge size="sm" tone="warning">
                    1 model · no fallback
                  </Badge>
                ) : null}
                <Badge size="sm" tone={toneToBadge(decisionTone(state))}>
                  {DECISION_STATE_LABELS[state]}
                </Badge>
              </button>
              {expanded ? (
                <div className="px-11 pb-3">
                  {readiness?.reason && state !== 'ready' ? (
                    <p className="text-xs text-muted-foreground">{readiness.reason}</p>
                  ) : null}
                  <ol className="mt-1 flex flex-col gap-1">
                    {decision.steps.map((step, index) => {
                      const resolved = readiness?.steps?.[index]
                      return (
                        <li
                          key={`${step.group}-${index}`}
                          className="flex flex-wrap items-center gap-2 text-xs"
                        >
                          <span className="w-5 tabular text-muted-foreground">{index + 1}</span>
                          <span className="font-medium">
                            {groupTitle(step.group)}
                            {step.effort ? ` · ${step.effort}` : ''}
                          </span>
                          {resolved?.skipped ? (
                            <span className="text-muted-foreground">skipped: no live model</span>
                          ) : (
                            <span className="font-mono text-muted-foreground">
                              {(resolved?.models ?? []).map(modelKeyLabel).join(', ')}
                            </span>
                          )}
                          {resolved?.skipped ? (
                            <button
                              type="button"
                              className="text-primary hover:underline"
                              onClick={() => onFix(step.group)}
                            >
                              bind {groupTitle(step.group)}
                            </button>
                          ) : null}
                        </li>
                      )
                    })}
                    {decision.kind === 'blocks' ? (
                      <li className="text-xs text-muted-foreground">
                        Answers on its own; calls no model.
                      </li>
                    ) : null}
                  </ol>
                </div>
              ) : null}
            </li>
          )
        })}
      </ul>
    </div>
  )
}

const FORMAT_BY_PROTOCOL: Record<string, string> = {
  'openai/chat-completions@1': 'chat_completions',
  'openai/responses@1': 'responses',
  'anthropic/messages@1': 'messages',
}

function BindSheet({
  view,
  group,
  index,
  onClose,
  onBind,
}: {
  view: RecipeSetupView
  group: SetupGroup
  index: number
  onClose: () => void
  onBind: (request: {
    slot: string
    connection: string
    model: string
    api_format?: string
    facts?: ModelFacts
  }) => Promise<boolean>
}) {
  const slot = `${group.id}.${index}`
  const recommendation = group.positions[index]
  const current = view.bindings[slot]
  const [connectionId, setConnectionId] = useState(
    current?.connection ?? view.connections[0]?.id ?? '',
  )
  const connection = view.connections.find((candidate) => candidate.id === connectionId)
  const [model, setModel] = useState(current?.model ?? '')
  const [search, setSearch] = useState('')
  const [apiFormat, setApiFormat] = useState(current?.api_format ?? '')
  const [contextWindow, setContextWindow] = useState(
    String(current?.facts.context_window_size ?? ''),
  )
  const [tools, setTools] = useState(
    current?.facts.capabilities?.includes('tools') ?? group.needs.tools ?? false,
  )
  const [vision, setVision] = useState(current?.facts.capabilities?.includes('vision') ?? false)
  const [saving, setSaving] = useState(false)
  const preset = modelProviderCatalog.find((provider) => provider.id === connection?.provider)
  const formats = (preset?.protocols ?? [])
    .map((protocol) => FORMAT_BY_PROTOCOL[protocol])
    .filter(Boolean)
  const listed = useMemo(() => {
    const query = search.trim().toLowerCase()
    return (connection?.models ?? [])
      .filter((id) => !query || id.toLowerCase().includes(query))
      .slice(0, 60)
  }, [connection, search])
  const listedContext = connection?.model_context?.[model]
  const unknownModel = model !== '' && !(current?.catalog && current.model === model)

  const bind = async () => {
    if (!connectionId || !model.trim()) return
    setSaving(true)
    const window = Number(contextWindow || listedContext || 0)
    const capabilities = ['chat', ...(tools ? ['tools'] : []), ...(vision ? ['vision'] : [])]
    await onBind({
      slot,
      connection: connectionId,
      model: model.trim(),
      api_format: apiFormat || undefined,
      facts: unknownModel
        ? {
            context_window_size: window || undefined,
            capabilities,
            ...(vision ? { modalities: { input: ['text', 'image'], output: ['text'] } } : {}),
          }
        : undefined,
    })
    setSaving(false)
  }

  return (
    <DetailSheet open onOpenChange={(open) => !open && onClose()} size="md">
      <DetailSheetHeader
        title={slotLabel(group, index)}
        description={`Used by ${decisionsUsingGroup(view.document, group.id).length} decisions. ${
          recommendation?.model ? `Recommended: ${recommendationLabel(recommendation)}.` : ''
        }`}
      />
      <DetailSheetBody className="flex flex-col gap-4 px-5 py-4">
        <div className="flex flex-wrap gap-1.5">
          {group.needs.tools ? <Badge tone="neutral">needs tool calls</Badge> : null}
          {group.needs.image_input ? <Badge tone="neutral">needs image input</Badge> : null}
          {group.needs.context_window ? (
            <Badge tone="neutral">context ≥ {formatTokens(group.needs.context_window)}</Badge>
          ) : null}
        </div>
        <div>
          <Label htmlFor="bind-connection">Source</Label>
          <select
            id="bind-connection"
            className="mt-1 h-9 w-full rounded-md border border-input bg-background px-2 text-sm"
            value={connectionId}
            onChange={(event) => {
              setConnectionId(event.target.value)
              setModel('')
              setApiFormat('')
            }}
          >
            {view.connections.map((candidate) => (
              <option key={candidate.id} value={candidate.id}>
                {candidate.name} · {candidate.provider_name}
              </option>
            ))}
          </select>
        </div>
        <div>
          <Label htmlFor="bind-model">Model</Label>
          <Input
            id="bind-model"
            className="mt-1 font-mono text-[13px]"
            placeholder={
              connection?.models?.length
                ? 'Pick below, or type its ID'
                : "The model's ID at this source"
            }
            value={model}
            onChange={(event) => setModel(event.target.value)}
          />
          {connection?.models?.length ? (
            <>
              <Input
                aria-label="Filter the source's models"
                className="mt-2 h-8 text-xs"
                placeholder={`Filter ${connection.models.length} models`}
                value={search}
                onChange={(event) => setSearch(event.target.value)}
              />
              <ul
                className="mt-1.5 max-h-48 overflow-y-auto rounded-lg border border-border"
                role="listbox"
                aria-label="Models"
              >
                {listed.map((id) => (
                  <li key={id}>
                    <button
                      type="button"
                      role="option"
                      aria-selected={id === model}
                      onClick={() => {
                        setModel(id)
                        const window = connection.model_context?.[id]
                        if (window) setContextWindow(String(window))
                      }}
                      className={cn(
                        'flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left font-mono text-xs hover:bg-accent/50',
                        id === model && 'bg-primary-soft',
                      )}
                    >
                      <span className="truncate">{id}</span>
                      {connection.model_context?.[id] ? (
                        <span className="shrink-0 text-muted-foreground">
                          {formatTokens(connection.model_context[id])}
                        </span>
                      ) : null}
                    </button>
                  </li>
                ))}
              </ul>
            </>
          ) : connection?.list_error ? (
            <p className="mt-1 text-xs text-muted-foreground">{connection.list_error}</p>
          ) : null}
        </div>
        {formats.length > 1 ? (
          <div>
            <Label>API</Label>
            <Segmented
              aria-label="API format"
              className="mt-1"
              value={apiFormat || 'auto'}
              onValueChange={(value) => setApiFormat(value === 'auto' ? '' : value)}
              options={[
                { value: 'auto', label: 'Auto' },
                ...formats.map((format) => ({ value: format, label: API_FORMAT_LABELS[format] })),
              ]}
            />
          </div>
        ) : null}
        <fieldset className="rounded-lg border border-border p-3">
          <legend className="px-1 text-xs text-muted-foreground">
            For a model the catalog doesn't know, the Router needs these facts to choose it
          </legend>
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <Label htmlFor="bind-context">Context window (tokens)</Label>
              <Input
                id="bind-context"
                inputMode="numeric"
                className="mt-1"
                placeholder={listedContext ? String(listedContext) : 'e.g. 131072'}
                value={contextWindow}
                onChange={(event) => setContextWindow(event.target.value.replace(/[^0-9]/g, ''))}
              />
            </div>
            <div className="flex flex-col justify-end gap-2 text-sm">
              <label className="flex items-center gap-2">
                <Checkbox
                  checked={tools}
                  onCheckedChange={(checked) => setTools(checked === true)}
                />{' '}
                Calls tools
              </label>
              <label className="flex items-center gap-2">
                <Checkbox
                  checked={vision}
                  onCheckedChange={(checked) => setVision(checked === true)}
                />{' '}
                Reads images
              </label>
            </div>
          </div>
          <p className="mt-2 text-xs text-muted-foreground">
            A catalog model keeps its card's facts. The test call checks tools and images either
            way.
          </p>
        </fieldset>
      </DetailSheetBody>
      <DetailSheetFooter>
        <Button variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        <Button
          onClick={() => void bind()}
          disabled={!connectionId || !model.trim() || saving}
          data-testid="recipe-setup-bind"
        >
          {saving ? <Loader2 className="animate-spin" /> : null}
          Use this model and test it
        </Button>
      </DetailSheetFooter>
    </DetailSheet>
  )
}
