import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ChevronDown,
  ChevronRight,
  FlaskConical,
  Info,
  Link2,
  Loader2,
  Plus,
  Replace,
  Unlink,
} from 'lucide-react'

import type {
  ModelFacts,
  ModelSuggestion,
  PositionReadiness,
  RecipeSetupBindRequest,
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
  Switch,
  cn,
} from '../ui'
import { bindRecipeSetupSlot, unbindRecipeSetupSlot } from '../utils/recipeSetupApi'
import { modelProviderCatalog } from './modelProviderCatalog'
import type { ApplyView } from './RecipeSetupPanels'
import {
  API_FORMAT_LABELS,
  DECISION_STATE_LABELS,
  POSITION_STATE_LABELS,
  batchFitIssues,
  batchOutcome,
  bindingTest,
  capabilityFit,
  decisionTone,
  decisionsUsingGroup,
  filterModels,
  formatNames,
  formatTokens,
  modelKeyLabel,
  nextDecisionNeedingModel,
  notOnSourcesLabel,
  positionReason,
  positionTone,
  recommendationLabel,
  replacementSlots,
  singleModelDecisions,
  slotLabel,
  slotName,
  slotsNeedingModel,
  stillMovingDecisions,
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
  const [binding, setBinding] = useState<{
    group: SetupGroup
    index: number
    scope?: BindScope
  } | null>(null)
  const [batch, setBatch] = useState<{ model: string; slots: string[] } | null>(null)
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
  const stillMoving = stillMovingDecisions(view)
  const singleGroups = [...new Set(single.flatMap((decision) => decision.groups))]
  const groupTitle = (id: string) =>
    view.document.groups.find((group) => group.id === id)?.title ?? id
  const replace = replacementSlots(view)
  const quickBind = async (slot: string, connection: string, model: string) => {
    const next = await apply(() => bindRecipeSetupSlot({ slot, connection, model }))
    if (next) void test([slot])
  }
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
      {batch ? (
        <BatchResult
          view={view}
          batch={batch}
          testing={testing !== null}
          onDismiss={() => setBatch(null)}
        />
      ) : null}
      {replace.length ? (
        <div data-testid="recipe-setup-replace">
          <Alert
            tone="warning"
            title={`${replace.length} ${replace.length === 1 ? 'position needs' : 'positions need'} a model your sources list`}
          >
            {formatNames(
              [
                ...new Set(
                  replace.map((item) => {
                    const binding = view.bindings[item.slot]
                    return binding
                      ? binding.model
                      : recommendationLabel(item.group.positions[item.index])
                  }),
                ),
              ],
              3,
            )}{' '}
            {replace.length === 1 ? 'is' : 'are'}{' '}
            {notOnSourcesLabel(view.connections, { lowercase: true })}. A gateway can still answer a
            name it doesn&apos;t serve with a model of its own, so only listed models go live.
            Replace each with one your sources list, or one model for all of them; the sheet
            suggests the ones that fit.
            <div className="mt-2 flex flex-wrap gap-2">
              {replace.length > 1 ? (
                <Button
                  size="sm"
                  onClick={() =>
                    setBinding({ group: replace[0].group, index: replace[0].index, scope: 'needs' })
                  }
                  data-testid="recipe-setup-replace-all"
                >
                  <Replace />
                  Replace all {replace.length} with one model
                </Button>
              ) : null}
              <Button
                size="sm"
                variant={replace.length > 1 ? 'outline' : 'default'}
                onClick={() => setBinding({ group: replace[0].group, index: replace[0].index })}
                data-testid="recipe-setup-replace-next"
              >
                {replace.length > 1 ? null : <Replace />}
                Replace {replace[0].label}
              </Button>
            </div>
          </Alert>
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
            {stillMoving.length
              ? ` ${formatNames(stillMoving)} ${stillMoving.length === 1 ? 'moves' : 'move'} along the ladder, and with one model on every rung ${stillMoving.length === 1 ? 'it keeps' : 'they keep'} that model.`
              : ''}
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
                        onQuickBind={(connection, model) => void quickBind(slot, connection, model)}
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
          key={`${binding.group.id}.${binding.index}.${binding.scope ?? 'slot'}`}
          view={view}
          group={binding.group}
          index={binding.index}
          initialScope={binding.scope}
          onClose={() => setBinding(null)}
          onBind={async (request) => {
            const next = await apply(() => bindRecipeSetupSlot(request))
            if (!next) return false
            const slots = request.slots ?? (request.slot ? [request.slot] : [])
            setBinding(null)
            setBatch(slots.length > 1 ? { model: request.model, slots } : null)
            void test(slots)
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
  onQuickBind,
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
  onQuickBind: (connection: string, model: string) => void
  onTest: () => void
  onUnbind: () => void
}) {
  const slot = `${group.id}.${index}`
  const binding: SetupBinding | undefined = position?.binding ?? view.bindings[slot]
  const state = position?.state ?? 'unbound'
  const test = bindingTest(view, binding)
  // A failed reply ends the test before its tool and image calls, and a reply from another
  // model shows nothing about this one.
  const untested = Boolean(
    test &&
      (!test.reply.ok ||
        state === 'not_on_source' ||
        (state === 'failing' && position?.answered_by)),
  )
  const connection = view.connections.find((candidate) => candidate.id === binding?.connection)
  const facts: ModelFacts | undefined = binding?.facts ?? recommendation.facts
  const availability = binding || !recommendation.model ? undefined : view.recommendations?.[slot]
  const listedOn = availability?.on?.[0]
  const listedSource = view.connections.find((candidate) => candidate.id === listedOn?.connection)
  const notListed = availability?.listing === 'not_listed'
  const needsReplacing = state === 'not_on_source' || notListed
  return (
    <li
      className="grid gap-2 px-4 py-3 md:grid-cols-[13rem_minmax(0,1fr)_auto] md:items-center"
      data-testid={`slot-${slot}`}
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
        ) : listedOn ? (
          <p className="flex flex-wrap items-center gap-1.5 text-sm">
            <span className="text-muted-foreground">
              On {listedSource?.name ?? listedOn.connection}:
            </span>
            <span className="truncate font-mono text-xs text-muted-foreground">
              {listedOn.model}
            </span>
          </p>
        ) : (
          <p className="text-sm text-muted-foreground">
            {notListed
              ? 'Replace it with a model your sources list'
              : recommendation.serve?.hf_id
                ? `Serve ${recommendation.serve.hf_id}, or bind any model`
                : 'Bind a model from a source'}
          </p>
        )}
        <div className="mt-1 flex flex-wrap items-center gap-1">
          {notListed ? (
            <Badge size="sm" tone="danger" data-testid="slot-state">
              {notOnSourcesLabel(view.connections)}
            </Badge>
          ) : (
            <Badge size="sm" tone={toneToBadge(positionTone(state))} data-testid="slot-state">
              {POSITION_STATE_LABELS[state]}
            </Badge>
          )}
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
              {test?.ok && state === 'live' ? (
                <Badge size="sm" tone="success">
                  ✓ {test.latency_ms} ms
                </Badge>
              ) : null}
            </>
          ) : null}
          {position && state !== 'live' && state !== 'unbound' ? (
            <span className="text-xs text-destructive-foreground" data-testid="slot-reason">
              {positionReason(position)}
            </span>
          ) : null}
          {position?.warnings?.map((warning) => (
            <span key={warning} className="text-xs text-warning-foreground">
              {warning}
            </span>
          ))}
        </div>
        {state === 'live' && position?.note ? (
          <p className="mt-1 flex items-start gap-1 text-xs text-muted-foreground">
            <Info className="mt-0.5 size-3 shrink-0" />
            {position.note}
          </p>
        ) : null}
      </div>
      <div className="flex gap-1.5 md:justify-end">
        {listedOn ? (
          <Button size="sm" onClick={() => onQuickBind(listedOn.connection, listedOn.model)}>
            Bind it
          </Button>
        ) : null}
        <Button
          size="sm"
          variant={binding && !needsReplacing ? 'outline' : listedOn ? 'outline' : 'default'}
          onClick={onBind}
          disabled={view.connections.length === 0}
        >
          {needsReplacing ? <Replace /> : null}
          {needsReplacing ? 'Replace' : binding ? 'Change' : listedOn ? 'Other' : 'Bind'}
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

// What a model the catalog doesn't know is taken to be until someone says otherwise: an agent's
// model today reads 256K tokens, calls tools and reads images. The test call checks the last two.
const DEFAULT_CONTEXT_WINDOW = 262144

type BindScope = 'slot' | 'level' | 'needs' | 'choose'

/** How a batch of slots fared: bound, then each slot's checks and its model's test. */
function BatchResult({
  view,
  batch,
  testing,
  onDismiss,
}: {
  view: RecipeSetupView
  batch: { model: string; slots: string[] }
  testing: boolean
  onDismiss: () => void
}) {
  const outcome = batchOutcome(view, batch.slots)
  const waiting = testing || outcome.pending.length > 0
  return (
    <div data-testid="recipe-setup-batch-result">
      <Alert
        tone={waiting ? 'info' : outcome.failed.length ? 'warning' : 'success'}
        title={`${batch.model} in ${batch.slots.length} slots${
          waiting ? ': testing' : `: ${outcome.live.length} live`
        }${!waiting && outcome.failed.length ? `, ${outcome.failed.length} not live` : ''}`}
      >
        {waiting
          ? `Checking each slot and testing the model with what they need: ${formatNames(
              batch.slots.map((slot) => slotName(view.document, slot)),
              4,
            )}.`
          : outcome.failed.length
            ? outcome.failed
                .map((item) => `${slotName(view.document, item.slot)}: ${item.reason}`)
                .join('. ') + '.'
            : `Every slot is live: ${formatNames(
                batch.slots.map((slot) => slotName(view.document, slot)),
                4,
              )}.`}
        <div className="mt-2">
          <Button size="sm" variant="outline" onClick={onDismiss}>
            Dismiss
          </Button>
        </div>
      </Alert>
    </div>
  )
}

function BindSheet({
  view,
  group,
  index,
  initialScope = 'slot',
  onClose,
  onBind,
}: {
  view: RecipeSetupView
  group: SetupGroup
  index: number
  initialScope?: BindScope
  onClose: () => void
  onBind: (request: RecipeSetupBindRequest) => Promise<boolean>
}) {
  const slot = `${group.id}.${index}`
  const recommendation = group.positions[index]
  const current = view.bindings[slot]
  const position = view.readiness.groups
    .find((candidate) => candidate.id === group.id)
    ?.positions.find((candidate) => candidate.slot === slot)
  const suggestions = view.suggestions?.[group.id] ?? []
  const [connectionId, setConnectionId] = useState(
    current?.connection ?? suggestions[0]?.connection ?? view.connections[0]?.id ?? '',
  )
  const connection = view.connections.find((candidate) => candidate.id === connectionId)
  const [model, setModel] = useState(current?.model ?? '')
  const [search, setSearch] = useState('')
  const [apiFormat, setApiFormat] = useState(current?.api_format ?? '')
  const [contextWindow, setContextWindow] = useState(
    String(current?.facts.context_window_size ?? DEFAULT_CONTEXT_WINDOW),
  )
  const [tools, setTools] = useState(current?.facts.capabilities?.includes('tools') ?? true)
  const [vision, setVision] = useState(current?.facts.capabilities?.includes('vision') ?? true)
  const [saving, setSaving] = useState(false)
  const needing = slotsNeedingModel(view)
  const scopes: Record<Exclude<BindScope, 'choose'>, string[]> = {
    slot: [slot],
    level: [...new Set([slot, ...needing.filter((other) => other.startsWith(`${group.id}.`))])],
    needs: [...new Set([slot, ...needing])],
  }
  const [scope, setScope] = useState<BindScope>(initialScope)
  const [chosenSlots, setChosenSlots] = useState<string[]>(
    scopes[initialScope === 'choose' ? 'needs' : initialScope],
  )
  const targets = scope === 'choose' ? chosenSlots : scopes[scope]
  const preset = modelProviderCatalog.find((provider) => provider.id === connection?.provider)
  const formats = (preset?.protocols ?? [])
    .map((protocol) => FORMAT_BY_PROTOCOL[protocol])
    .filter(Boolean)
  const decisionModels = new Set(connection?.decision_models ?? [])
  const recommendedIds = new Set((connection?.recommended ?? []).map((item) => item.model))
  const listed = useMemo(
    () => filterModels(connection?.models ?? [], search).slice(0, 80),
    [connection, search],
  )
  const listedContext = connection?.model_context?.[model]
  const chosen = suggestions.find(
    (suggestion) => suggestion.connection === connectionId && suggestion.model === model,
  )
  const carded = Boolean(chosen?.catalog || (current?.catalog && current.model === model))
  const notListedModel =
    model.trim() !== '' &&
    Boolean(connection?.models?.length) &&
    !connection?.models?.includes(model.trim())
  const replacing =
    position?.state === 'not_on_source' || view.recommendations?.[slot]?.listing === 'not_listed'

  const pick = (connectionChoice: string, modelChoice: string, facts?: ModelFacts) => {
    setConnectionId(connectionChoice)
    setModel(modelChoice)
    const window =
      facts?.context_window_size ??
      view.connections.find((candidate) => candidate.id === connectionChoice)?.model_context?.[
        modelChoice
      ]
    setContextWindow(String(window ?? DEFAULT_CONTEXT_WINDOW))
  }

  const cardFacts = chosen?.facts ?? (current?.model === model ? current.facts : undefined)
  const fitIssues =
    targets.length > 1 && model.trim()
      ? batchFitIssues(
          view.document,
          targets,
          carded
            ? {
                contextWindow: cardFacts?.context_window_size,
                tools: Boolean(cardFacts?.capabilities?.includes('tools')),
                vision: Boolean(cardFacts?.capabilities?.includes('vision')),
              }
            : { contextWindow: Number(contextWindow || listedContext || 0), tools, vision },
        )
      : []

  const bind = async () => {
    if (!connectionId || !model.trim() || targets.length === 0) return
    setSaving(true)
    const window = Number(contextWindow || listedContext || 0)
    const capabilities = ['chat', ...(tools ? ['tools'] : []), ...(vision ? ['vision'] : [])]
    await onBind({
      ...(targets.length > 1 ? { slots: targets } : { slot: targets[0] }),
      connection: connectionId,
      model: model.trim(),
      api_format: apiFormat || undefined,
      facts: carded
        ? undefined
        : {
            context_window_size: window || undefined,
            capabilities,
            ...(vision ? { modalities: { input: ['text', 'image'], output: ['text'] } } : {}),
          },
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
      <DetailSheetBody className="flex flex-col gap-5 px-5 py-4">
        <div className="flex flex-wrap gap-1.5">
          {group.needs.tools ? <Badge tone="neutral">needs tool calls</Badge> : null}
          {group.needs.image_input ? <Badge tone="neutral">needs image input</Badge> : null}
          {group.needs.context_window ? (
            <Badge tone="neutral">context ≥ {formatTokens(group.needs.context_window)}</Badge>
          ) : null}
        </div>
        {replacing ? (
          <Alert tone="warning" title="Replace this model">
            {position?.state === 'not_on_source'
              ? `${positionReason(position)}.`
              : `${recommendationLabel(recommendation)} is ${notOnSourcesLabel(view.connections, { lowercase: true })}.`}{' '}
            Pick a model your source lists.
          </Alert>
        ) : null}
        {suggestions.length ? (
          <section aria-labelledby="bind-suggestions">
            <h4 id="bind-suggestions" className="text-sm font-medium">
              Suggested from your sources
            </h4>
            <p className="mt-0.5 text-xs text-muted-foreground">
              Listed models that meet this level&apos;s needs as far as their cards say; the test
              call checks the rest.
            </p>
            <ul className="mt-2 flex flex-col gap-1.5" data-testid="bind-suggestions">
              {suggestions.map((suggestion) => (
                <SuggestionRow
                  key={`${suggestion.connection}/${suggestion.model}`}
                  suggestion={suggestion}
                  source={
                    view.connections.find((candidate) => candidate.id === suggestion.connection)
                      ?.name ?? suggestion.connection
                  }
                  selected={suggestion.connection === connectionId && suggestion.model === model}
                  onPick={() => pick(suggestion.connection, suggestion.model, suggestion.facts)}
                />
              ))}
            </ul>
          </section>
        ) : null}
        <section className="flex flex-col gap-3" aria-label="Choose a model">
          <div className="grid gap-1.5">
            <Label htmlFor="bind-connection">Source</Label>
            <select
              id="bind-connection"
              className="h-9 w-full rounded-md border border-input bg-background px-2 text-sm"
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
          <div className="grid gap-1.5">
            <Label htmlFor="bind-model">Model</Label>
            <Input
              id="bind-model"
              className="font-mono text-[13px]"
              placeholder={
                connection?.models?.length
                  ? 'Pick one it lists, or type its ID'
                  : "The model's ID at this source"
              }
              value={model}
              onChange={(event) => setModel(event.target.value)}
            />
            {notListedModel ? (
              <p className="text-xs text-warning-foreground">
                {connection?.name} doesn&apos;t list this model. It goes live only if its test call
                answers as this model.
              </p>
            ) : null}
            {connection?.models?.length ? (
              <div className="overflow-hidden rounded-lg border border-border">
                <Input
                  aria-label="Filter the source's models"
                  className="h-8 rounded-none border-0 border-b text-xs shadow-none focus-visible:ring-0"
                  placeholder={`Filter ${connection.models.length} models`}
                  value={search}
                  onChange={(event) => setSearch(event.target.value)}
                />
                <ul className="max-h-44 overflow-y-auto" role="listbox" aria-label="Models">
                  {listed.map((id) => (
                    <li key={id}>
                      <button
                        type="button"
                        role="option"
                        aria-selected={id === model}
                        onClick={() => pick(connection.id, id)}
                        className={cn(
                          'flex w-full items-center gap-2 px-2.5 py-1.5 text-left text-xs hover:bg-accent/50',
                          id === model && 'bg-primary-soft',
                        )}
                      >
                        <span className="min-w-0 flex-1 truncate font-mono">{id}</span>
                        {recommendedIds.has(id) ? (
                          <Badge size="sm" tone="success">
                            recommended
                          </Badge>
                        ) : null}
                        {decisionModels.has(id) ? (
                          <Badge size="sm" tone="outline">
                            decision model
                          </Badge>
                        ) : null}
                        {connection.model_context?.[id] ? (
                          <span className="shrink-0 tabular text-muted-foreground">
                            {formatTokens(connection.model_context[id])}
                          </span>
                        ) : null}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ) : connection?.list_error ? (
              <p className="text-xs text-muted-foreground">{connection.list_error}</p>
            ) : null}
          </div>
          {formats.length > 1 ? (
            <div className="grid gap-1.5">
              <Label>API</Label>
              <Segmented
                aria-label="API format"
                value={apiFormat || 'auto'}
                onValueChange={(value) => setApiFormat(value === 'auto' ? '' : value)}
                options={[
                  { value: 'auto', label: 'Auto' },
                  ...formats.map((format) => ({ value: format, label: API_FORMAT_LABELS[format] })),
                ]}
              />
            </div>
          ) : null}
        </section>
        <SlotScope
          view={view}
          group={group}
          slot={slot}
          scope={scope}
          scopes={scopes}
          chosen={chosenSlots}
          issues={fitIssues}
          onScope={setScope}
          onChosen={setChosenSlots}
        />
        {model.trim() ? (
          carded ? (
            <p className="rounded-lg bg-surface-subtle px-3 py-2 text-xs text-muted-foreground">
              Facts from the catalog card:{' '}
              {[
                chosen?.facts?.context_window_size
                  ? `context ${formatTokens(chosen.facts.context_window_size)}`
                  : null,
                chosen?.facts?.capabilities?.includes('tools') ? 'tools' : null,
                chosen?.facts?.capabilities?.includes('vision') ? 'images' : null,
              ]
                .filter(Boolean)
                .join(' · ') || 'kept as the card declares them'}
              . The test call checks tools and images.
            </p>
          ) : (
            <ModelFactsFields
              group={group}
              contextWindow={contextWindow}
              listedContext={listedContext}
              tools={tools}
              vision={vision}
              onContextWindow={setContextWindow}
              onTools={setTools}
              onVision={setVision}
            />
          )
        ) : null}
      </DetailSheetBody>
      <DetailSheetFooter>
        <Button variant="ghost" onClick={onClose}>
          Cancel
        </Button>
        <Button
          onClick={() => void bind()}
          disabled={!connectionId || !model.trim() || saving || targets.length === 0}
          data-testid="recipe-setup-bind"
        >
          {saving ? <Loader2 className="animate-spin" /> : null}
          {targets.length > 1
            ? `Use it in ${targets.length} slots and test`
            : 'Use this model and test it'}
        </Button>
      </DetailSheetFooter>
    </DetailSheet>
  )
}

/** Which slots the model goes to: this one, its level's or every one that needs a model, or a choice. */
function SlotScope({
  view,
  group,
  slot,
  scope,
  scopes,
  chosen,
  issues,
  onScope,
  onChosen,
}: {
  view: RecipeSetupView
  group: SetupGroup
  slot: string
  scope: BindScope
  scopes: Record<Exclude<BindScope, 'choose'>, string[]>
  chosen: string[]
  issues: Array<{ slot: string; missing: string[] }>
  onScope: (scope: BindScope) => void
  onChosen: (slots: string[]) => void
}) {
  const options: Array<{ value: BindScope; label: string; hint: string }> = [
    {
      value: 'slot',
      label: `Only ${slotLabel(group, Number(slot.split('.')[1]))}`,
      hint: '1 slot',
    },
    ...(scopes.level.length > 1
      ? [
          {
            value: 'level' as const,
            label: `${group.title}'s slots that need a model`,
            hint: `${scopes.level.length} slots`,
          },
        ]
      : []),
    ...(scopes.needs.length > scopes.level.length
      ? [
          {
            value: 'needs' as const,
            label: 'Every slot that needs a model',
            hint: `${scopes.needs.length} slots`,
          },
        ]
      : []),
    {
      value: 'choose',
      label: 'Choose slots',
      hint: scope === 'choose' ? `${chosen.length} chosen` : '',
    },
  ]
  const rows = view.document.groups.flatMap((candidate) => {
    const readiness = view.readiness.groups.find((item) => item.id === candidate.id)
    return candidate.positions.map((_, position) => ({
      slot: readiness?.positions[position]?.slot ?? `${candidate.id}.${position}`,
      label: slotLabel(candidate, position),
      state: readiness?.positions[position]?.state ?? 'unbound',
    }))
  })
  return (
    <section aria-labelledby="bind-scope" data-testid="bind-scope">
      <h4 id="bind-scope" className="text-sm font-medium">
        Use it for
      </h4>
      <div className="mt-2 grid gap-1.5" role="radiogroup" aria-labelledby="bind-scope">
        {options.map((option) => (
          <button
            key={option.value}
            type="button"
            role="radio"
            aria-checked={scope === option.value}
            onClick={() => onScope(option.value)}
            className={cn(
              'flex items-center gap-3 rounded-lg border px-3 py-2 text-left text-sm transition-colors',
              scope === option.value
                ? 'border-primary bg-primary-soft'
                : 'border-border hover:bg-accent/50',
            )}
          >
            <span
              className={cn(
                'grid size-4 shrink-0 place-items-center rounded-full border',
                scope === option.value ? 'border-primary' : 'border-input',
              )}
              aria-hidden="true"
            >
              {scope === option.value ? <span className="size-2 rounded-full bg-primary" /> : null}
            </span>
            <span className="min-w-0 flex-1 truncate">{option.label}</span>
            <span className="shrink-0 text-xs text-muted-foreground">{option.hint}</span>
          </button>
        ))}
      </div>
      {scope === 'choose' ? (
        <ul
          className="mt-2 max-h-48 divide-y divide-border overflow-y-auto rounded-lg border border-border"
          aria-label="Slots"
        >
          {rows.map((row) => (
            <li key={row.slot}>
              <label className="flex items-center gap-2.5 px-3 py-1.5 text-sm">
                <Checkbox
                  checked={chosen.includes(row.slot)}
                  onCheckedChange={(checked) =>
                    onChosen(
                      checked === true
                        ? [...chosen, row.slot]
                        : chosen.filter((other) => other !== row.slot),
                    )
                  }
                  aria-label={row.label}
                />
                <span className="min-w-0 flex-1 truncate">{row.label}</span>
                <Badge size="sm" tone={toneToBadge(positionTone(row.state))}>
                  {POSITION_STATE_LABELS[row.state]}
                </Badge>
              </label>
            </li>
          ))}
        </ul>
      ) : null}
      {issues.length ? (
        <p className="mt-2 text-xs text-warning-foreground" data-testid="bind-scope-issues">
          {issues
            .map(
              (issue) =>
                `${slotName(view.document, issue.slot)} needs ${issue.missing.join(' and ')}`,
            )
            .join('; ')}
          , which the model&apos;s facts don&apos;t declare.
        </p>
      ) : null}
    </section>
  )
}

const FIT_LABELS: Record<ModelSuggestion['fit'], string> = {
  fits: '✓ fits',
  unknown: '? the test decides',
  small_context: '⚠ small context',
}

function SuggestionRow({
  suggestion,
  source,
  selected,
  onPick,
}: {
  suggestion: ModelSuggestion
  source: string
  selected: boolean
  onPick: () => void
}) {
  return (
    <li>
      <button
        type="button"
        onClick={onPick}
        aria-pressed={selected}
        className={cn(
          'flex w-full items-center gap-3 rounded-lg border px-3 py-2 text-left transition-colors',
          selected ? 'border-primary bg-primary-soft' : 'border-border hover:bg-accent/50',
        )}
      >
        <span className="min-w-0 flex-1">
          <span className="block truncate font-mono text-xs">{suggestion.model}</span>
          <span className="block text-xs text-muted-foreground">
            {source}
            {suggestion.facts?.context_window_size
              ? ` · context ${formatTokens(suggestion.facts.context_window_size)}`
              : ''}
            {suggestion.recommended ? ' · the recommended model' : ''}
          </span>
        </span>
        <Badge
          size="sm"
          tone={
            suggestion.fit === 'fits'
              ? 'success'
              : suggestion.fit === 'small_context'
                ? 'warning'
                : 'outline'
          }
        >
          {FIT_LABELS[suggestion.fit]}
        </Badge>
      </button>
    </li>
  )
}

/** What the Router needs to know of a model the catalog doesn't: its context window and capabilities. */
function ModelFactsFields({
  group,
  contextWindow,
  listedContext,
  tools,
  vision,
  onContextWindow,
  onTools,
  onVision,
}: {
  group: SetupGroup
  contextWindow: string
  listedContext?: number
  tools: boolean
  vision: boolean
  onContextWindow: (value: string) => void
  onTools: (value: boolean) => void
  onVision: (value: boolean) => void
}) {
  return (
    <section className="rounded-xl border border-border" data-testid="bind-facts">
      <header className="border-b border-border px-4 py-3">
        <h4 className="text-sm font-medium">Model facts</h4>
        <p className="mt-0.5 text-xs text-muted-foreground">
          Needed because the catalog doesn&apos;t know this model: the Router only chooses a model
          whose limits and capabilities it knows. The test call checks tools and images.
        </p>
      </header>
      <div className="grid gap-x-6 gap-y-4 px-4 py-4 sm:grid-cols-2">
        <div className="grid content-start gap-1.5">
          <Label htmlFor="bind-context">Context window</Label>
          <div className="relative">
            <Input
              id="bind-context"
              inputMode="numeric"
              className="pr-16 tabular"
              placeholder={listedContext ? String(listedContext) : 'e.g. 131072'}
              value={contextWindow}
              onChange={(event) => onContextWindow(event.target.value.replace(/[^0-9]/g, ''))}
            />
            <span className="pointer-events-none absolute inset-y-0 right-3 flex items-center text-xs text-muted-foreground">
              tokens
            </span>
          </div>
          <p className="text-xs text-muted-foreground">
            {listedContext
              ? `${formatTokens(listedContext)}, as the source lists it.`
              : group.needs.context_window
                ? `This level's requests can need ${formatTokens(group.needs.context_window)}.`
                : 'The longest prompt and reply it takes.'}
          </p>
        </div>
        <div className="grid content-start gap-1.5">
          <span className="text-sm font-medium leading-none">Capabilities</span>
          <div className="divide-y divide-border rounded-lg border border-border">
            <FactToggle
              id="bind-tools"
              label="Calls tools"
              hint={group.needs.tools ? 'This level needs it' : 'Optional here'}
              checked={tools}
              onChange={onTools}
            />
            <FactToggle
              id="bind-vision"
              label="Reads images"
              hint={group.needs.image_input ? 'This level needs it' : 'Optional here'}
              checked={vision}
              onChange={onVision}
            />
          </div>
        </div>
      </div>
    </section>
  )
}

function FactToggle({
  id,
  label,
  hint,
  checked,
  onChange,
}: {
  id: string
  label: string
  hint: string
  checked: boolean
  onChange: (value: boolean) => void
}) {
  return (
    <div className="flex items-center justify-between gap-3 px-3 py-2">
      <label htmlFor={id} className="min-w-0">
        <span className="block text-sm">{label}</span>
        <span className="block text-xs text-muted-foreground">{hint}</span>
      </label>
      <Switch id={id} size="sm" checked={checked} onCheckedChange={onChange} />
    </div>
  )
}
