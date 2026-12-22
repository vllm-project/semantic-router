import { ArrowRight, BrainCircuit } from 'lucide-react'
import React from 'react'

import {
  Button,
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  IconTile,
  Skeleton,
  StatusLabel,
  cn,
} from '../ui'
import { formatRouterModelLabel } from '../components/routerModelPresentation'
import type { RouterModelsInfo } from '../utils/routerRuntime'
import type { RouterConfig } from './dashboardPageTypes'
import {
  buildIntelligenceRoutingScopes,
  decisionModelHealth,
} from './dashboardRouterIntelligenceSupport'
import type { ModelRuntimeInventory } from './decisionModelManagement'
import type { DecisionObservations } from './useDecisionObservations'

interface DashboardRouterIntelligenceProps {
  config: RouterConfig | null
  /** Still loading the configuration, as opposed to having failed to. */
  loading: boolean
  inventory?: ModelRuntimeInventory | null
  routerModels?: RouterModelsInfo | null
  /** Recent decision calls, which state an external decision API's health. */
  decisionObservations?: DecisionObservations | null
  onConfigure: () => void
  /** Opens every recipe; shown when the card lists only the first ones. */
  onViewAll?: () => void
  className?: string
}

/** Recipes the card lists before "View all"; the rest of a large config is one click away. */
export const INTELLIGENCE_SCOPE_LIMIT = 8

function Chips({ items }: { items: Array<{ name: string; kind?: string }> }) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {items.map(({ name, kind }) => (
        <span
          key={`${kind ?? ''}:${name}`}
          className="inline-flex h-6 items-center gap-1.5 rounded-md border border-border bg-surface px-2 text-xs"
        >
          <span className="font-medium text-foreground">{name}</span>
          {kind ? <span className="text-subtle-foreground">{kind}</span> : null}
        </span>
      ))}
    </div>
  )
}

/** The decision model with its deployment state, and what each recipe asks it. */
export default function DashboardRouterIntelligence({
  config,
  loading,
  inventory,
  routerModels,
  decisionObservations,
  onConfigure,
  onViewAll,
  className,
}: DashboardRouterIntelligenceProps) {
  const health = config
    ? decisionModelHealth(config, inventory, routerModels, decisionObservations)
    : null
  const allScopes = React.useMemo(
    () => (config ? buildIntelligenceRoutingScopes(config) : []),
    [config],
  )
  const scopes = allScopes.slice(0, INTELLIGENCE_SCOPE_LIMIT)

  return (
    <Card
      aria-labelledby="router-intelligence-title"
      role="region"
      className={cn('flex flex-col', className)}
    >
      <CardHeader>
        <CardTitle id="router-intelligence-title">Router intelligence</CardTitle>
        <CardDescription>The decision model and what each recipe asks it.</CardDescription>
        <CardAction>
          <Button variant="ghost" size="xs" onClick={onConfigure}>
            Manage decision model
            <ArrowRight />
          </Button>
        </CardAction>
      </CardHeader>
      <CardContent className="flex flex-col gap-5 pt-3">
        {health ? (
          <div
            className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-lg border border-border bg-surface-subtle/60 px-3.5 py-3"
            data-testid="decision-model-overview"
          >
            <IconTile icon={BrainCircuit} tone="violet" size="md" />
            <div className="flex min-w-48 flex-1 flex-col">
              <span className="text-xs text-subtle-foreground">Decision model</span>
              <h3 className="truncate font-mono text-[13.5px] font-semibold">{health.model}</h3>
              <p className="text-xs text-muted-foreground">
                Answers learned signals, custom questions and decision selectors.
              </p>
            </div>
            <div className="flex min-w-0 max-w-full flex-col items-start gap-1 sm:max-w-[55%] sm:items-end">
              <StatusLabel tone={health.tone}>{health.label}</StatusLabel>
              <span className="text-xs text-muted-foreground sm:text-right">{health.detail}</span>
            </div>
          </div>
        ) : loading ? (
          <Skeleton className="h-[74px] w-full rounded-lg" />
        ) : (
          <p className="text-[13px] text-muted-foreground">The configuration did not load.</p>
        )}

        {scopes.length > 0 ? (
          <div className="flex flex-col gap-2">
            <h3 className="flex items-baseline justify-between gap-3 text-xs font-medium text-subtle-foreground">
              <span>Configured routing</span>
              {allScopes.length > scopes.length ? (
                <span className="tabular">
                  First {scopes.length} of {allScopes.length.toLocaleString()} recipes
                </span>
              ) : null}
            </h3>
            <div className="flex flex-col divide-y divide-border rounded-lg border border-border">
              {scopes.map((scope) => {
                const signalCount = scope.signals.reduce(
                  (total, group) => total + group.names.length,
                  0,
                )
                return (
                  <details key={scope.id} className="group/scope">
                    <summary className="flex cursor-pointer list-none items-center gap-3 px-3.5 py-2.5 outline-none transition-colors before:size-1.5 before:shrink-0 before:-rotate-45 before:border-b-[1.5px] before:border-r-[1.5px] before:border-subtle-foreground before:transition-transform before:content-[''] hover:bg-accent/50 focus-visible:ring-[3px] focus-visible:ring-ring/40 group-open/scope:before:rotate-45 [&::-webkit-details-marker]:hidden">
                      <span className="flex min-w-0 flex-1 flex-col">
                        <strong className="truncate text-[13px] font-medium">{scope.label}</strong>
                        {scope.entrypoints.length > 0 ? (
                          <span className="truncate font-mono text-[11.5px] text-subtle-foreground">
                            {scope.entrypoints.join(', ')}
                          </span>
                        ) : null}
                      </span>
                      <span className="shrink-0 text-xs text-muted-foreground tabular">
                        {scope.questions.length} questions · {signalCount} other signals ·{' '}
                        {scope.projections.length} projections
                      </span>
                    </summary>
                    <div className="flex flex-col gap-3 border-t border-border bg-surface-subtle/40 px-3.5 py-3">
                      {scope.questions.length > 0 ? (
                        <div className="flex flex-col gap-1.5">
                          <h4 className="text-xs text-subtle-foreground">Custom questions</h4>
                          <Chips items={scope.questions} />
                        </div>
                      ) : null}
                      {scope.signals.map(({ type, names }) => (
                        <div className="flex flex-col gap-1.5" key={type}>
                          <h4 className="text-xs text-subtle-foreground">
                            {formatRouterModelLabel(type)} signals
                          </h4>
                          <Chips items={names.map((name) => ({ name }))} />
                        </div>
                      ))}
                      {scope.projections.length > 0 ? (
                        <div className="flex flex-col gap-1.5">
                          <h4 className="text-xs text-subtle-foreground">Projections</h4>
                          <Chips items={scope.projections} />
                        </div>
                      ) : null}
                      {!scope.questions.length && !signalCount && !scope.projections.length ? (
                        <p className="text-[13px] text-muted-foreground">
                          No signals or projections configured.
                        </p>
                      ) : null}
                    </div>
                  </details>
                )
              })}
            </div>
            {allScopes.length > scopes.length && onViewAll ? (
              <Button variant="ghost" size="xs" className="self-start" onClick={onViewAll}>
                View all {allScopes.length.toLocaleString()} recipes
                <ArrowRight />
              </Button>
            ) : null}
          </div>
        ) : null}
      </CardContent>
    </Card>
  )
}
