import { useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type { LucideIcon } from 'lucide-react'
import { ChevronRight, ExternalLink, Scale, ScrollText } from 'lucide-react'

import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
  CopyButton,
  IconTile,
  cn,
} from '../ui'
import type { ModelStep, TurnTrace } from './routingMemoryTypes'
import { COST_PARTS, FEEDBACK_COLORS, formatUsd, stepKey } from './routingMemoryLayout'
import { FEEDBACK_ICONS } from './routingMemoryIcons'
import { isScored, shortRecordId } from './routingMemoryScoring'
import { ModelLabel } from '../components/marks/BrandMarks.tsx'

/** One label and its value in a facts list (`<dl>`). */
export function Fact({
  label,
  icon: Icon,
  value,
}: {
  label: string
  icon?: LucideIcon
  value: ReactNode
}) {
  return (
    <div className="flex min-w-0 items-start justify-between gap-3 py-1 text-xs">
      <dt className="flex shrink-0 items-center gap-1.5 text-muted-foreground">
        {Icon ? <Icon aria-hidden="true" className="size-3.5 shrink-0" strokeWidth={2} /> : null}
        {label}
      </dt>
      <dd className="min-w-0 text-right font-mono tabular-nums text-foreground [overflow-wrap:anywhere]">
        {value}
      </dd>
    </div>
  )
}

interface PolicyRow {
  label: string
  step: ModelStep
  cost: number
  color: string
}

function PolicyRows({ turn }: { turn: TurnTrace }) {
  const cf = turn.counterfactual
  const actual: PolicyRow = {
    label: 'Actual',
    step: turn.step,
    cost: turn.cost.total,
    color: '#0072B2',
  }
  const rows: PolicyRow[] = [
    actual,
    { label: 'Always keep', ...cf.always_keep, color: '#999999' },
    { label: 'Always best', ...cf.always_best, color: '#E69F00' },
  ]
  const max = Math.max(...rows.map((row) => row.cost), 1e-9)
  const sameAsActual = (row: PolicyRow) =>
    row !== actual &&
    stepKey(row.step) === stepKey(actual.step) &&
    Math.abs(row.cost - actual.cost) < 1e-9
  return (
    <table className="w-full table-fixed text-xs">
      <caption className="sr-only">This turn's cost against the counterfactual policies</caption>
      <colgroup>
        <col className="w-[5.75rem]" />
        <col />
        <col className="w-[4.5rem]" />
      </colgroup>
      <thead className="sr-only">
        <tr>
          <th scope="col">Policy</th>
          <th scope="col">Step</th>
          <th scope="col">Cost</th>
        </tr>
      </thead>
      <tbody className="tabular-nums">
        {rows.map((row) => (
          <tr key={row.label} className="align-top">
            <th
              scope="row"
              className={cn(
                'py-1.5 pr-2 text-left',
                row === actual
                  ? 'font-medium text-foreground'
                  : 'font-normal text-muted-foreground',
              )}
            >
              {row.label}
            </th>
            <td className="py-1.5 pr-3">
              {sameAsActual(row) ? (
                <span className="text-subtle-foreground">Same step and cost as actual</span>
              ) : (
                <span className="flex min-w-0 flex-col gap-1">
                  <ModelLabel
                    model={row.step.model}
                    effort={row.step.effort}
                    size={13}
                    compact
                    className="max-w-full"
                  />
                  <span className="h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden="true">
                    <span
                      className="block h-full origin-left rounded-full transition-transform duration-500 ease-out"
                      style={{ transform: `scaleX(${row.cost / max})`, background: row.color }}
                    />
                  </span>
                </span>
              )}
            </td>
            <td
              className={cn(
                'py-1.5 text-right font-mono',
                sameAsActual(row) && 'text-subtle-foreground',
              )}
            >
              {formatUsd(row.cost)}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

/** The turn's spend by part; nothing for a model without prices, whose records' own cost is the total, unsplit. */
function CostSplit({ cost }: { cost: TurnTrace['cost'] }) {
  const split = COST_PARTS.reduce((sum, part) => sum + cost[part.key], 0)
  if (!(split > 0)) return null
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex h-1.5 gap-px overflow-hidden rounded-full bg-muted" aria-hidden="true">
        {COST_PARTS.map((part) =>
          cost[part.key] > 0 ? (
            <span
              key={part.key}
              className="h-full"
              style={{ width: `${(cost[part.key] / split) * 100}%`, background: part.color }}
            />
          ) : null,
        )}
      </div>
      <dl className="grid grid-cols-2 gap-x-4">
        {COST_PARTS.map((part) => (
          <div
            key={part.key}
            className="flex min-w-0 items-center justify-between gap-2 py-0.5 text-xs"
          >
            <dt className="flex min-w-0 items-center gap-1.5 text-muted-foreground">
              <span
                aria-hidden="true"
                className="size-2 shrink-0 rounded-full"
                style={{ background: part.color }}
              />
              <span className="truncate">{part.label}</span>
            </dt>
            <dd className="font-mono tabular-nums text-foreground">{formatUsd(cost[part.key])}</dd>
          </div>
        ))}
      </dl>
    </div>
  )
}

/** A utility difference to 4 dp, signed only when it isn't zero at that precision. */
function signed(value: number): string {
  const rounded = Math.round(value * 1e4) / 1e4
  return `${rounded > 0 ? '+' : rounded < 0 ? '−' : ''}${Math.abs(rounded).toFixed(4)}`
}

const plural = (count: number, one: string, many: string) =>
  `${count.toLocaleString()} ${count === 1 ? one : many}`

/** How the turn's answer went, as the next turn showed it. */
function outcomeText(outcome: TurnTrace['outcome']): string {
  if (!outcome) return 'pending'
  if (outcome.session_end) return 'session ended'
  const parts = [
    outcome.feedback,
    outcome.tool_failures ? plural(outcome.tool_failures, 'tool failure', 'tool failures') : null,
    outcome.test && outcome.test !== 'none' ? `test ${outcome.test}` : null,
    outcome.retry ? 'retried' : null,
    outcome.interrupt ? 'interrupted' : null,
  ].filter(Boolean)
  return parts.length ? parts.join(', ') : '—'
}

/** The turn's Replay records: how many, and the ids the API lists, to copy or open. */
function ReplayRecords({ turn }: { turn: TurnTrace }) {
  const [open, setOpen] = useState(false)
  const ids = turn.replay_ids
  if (ids.length === 0) return null
  const count = Math.max(turn.requests, ids.length)
  return (
    <Collapsible open={open} onOpenChange={setOpen} className="border-t border-border/60 pt-2.5">
      <CollapsibleTrigger className="group inline-flex items-center gap-1.5 rounded-md py-0.5 pr-1.5 text-xs text-foreground outline-none hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/40">
        <ChevronRight
          aria-hidden="true"
          className="size-3.5 text-muted-foreground transition-transform duration-200 group-data-[state=open]:rotate-90"
        />
        <ScrollText aria-hidden="true" className="size-3.5 text-muted-foreground" />
        <span className="font-medium">{plural(count, 'record', 'records')}</span>
        {ids.length < count ? (
          <span className="text-subtle-foreground">· first {ids.length} listed</span>
        ) : null}
      </CollapsibleTrigger>
      <CollapsibleContent>
        <ul
          aria-label={`Replay records of turn ${turn.turn}`}
          className="grid grid-cols-[repeat(auto-fill,minmax(10.5rem,1fr))] gap-1.5 pt-2"
        >
          {ids.map((id) => (
            <li
              key={id}
              className="flex min-w-0 items-center gap-0.5 rounded-md border border-border/70 bg-surface-subtle/60 py-0.5 pl-2 pr-0.5"
            >
              <code
                title={id}
                className="min-w-0 flex-1 truncate font-mono text-[11.5px] text-foreground/90"
              >
                {shortRecordId(id)}
              </code>
              <CopyButton
                value={id}
                label={`Copy record ${shortRecordId(id)}`}
                className="size-6"
              />
              <Link
                to={`/observe/requests/${encodeURIComponent(id)}`}
                aria-label={`Open record ${shortRecordId(id)}`}
                title="Open the record"
                className="grid size-6 shrink-0 place-items-center rounded-md text-subtle-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-[3px] focus-visible:ring-ring/40 focus-visible:outline-none"
              >
                <ExternalLink aria-hidden="true" className="size-3.5" />
              </Link>
            </li>
          ))}
        </ul>
      </CollapsibleContent>
    </Collapsible>
  )
}

/** How the turn's answer went, beside the icon of the feedback the next turn gave it. */
const FEEDBACK_COLOR: Record<string, string> = FEEDBACK_COLORS

function Outcome({ outcome }: { outcome: TurnTrace['outcome'] }) {
  const feedback = outcome && !outcome.session_end ? outcome.feedback : null
  const Icon = feedback ? FEEDBACK_ICONS[feedback] : undefined
  return (
    <span className="inline-flex items-start gap-1.5">
      {Icon && feedback ? (
        <Icon
          aria-hidden="true"
          className="mt-px size-3.5 shrink-0"
          strokeWidth={2.2}
          style={{ color: FEEDBACK_COLOR[feedback] }}
        />
      ) : null}
      {outcomeText(outcome)}
    </span>
  )
}

/** What the turn cost against the counterfactual policies, how it went, and its records. */
export function CounterfactualCard({ turn, className }: { turn: TurnTrace; className?: string }) {
  return (
    <Card className={cn('gap-3', className)}>
      <CardHeader>
        <CardTitle className="flex items-center gap-2.5">
          <IconTile icon={Scale} tone="blue" size="xs" />
          Counterfactual
        </CardTitle>
      </CardHeader>
      <CardContent className="@container flex flex-col gap-3 pt-0">
        <div className="grid gap-3 @[38rem]:grid-cols-2 @[38rem]:gap-x-8">
          <PolicyRows turn={turn} />
          <div className="flex flex-col gap-2">
            <CostSplit cost={turn.cost} />
            <dl className="border-t border-border/60 pt-1">
              {isScored(turn) ? (
                <Fact label="Margin over keep" value={signed(turn.margin)} />
              ) : null}
              <Fact label="Outcome" value={<Outcome outcome={turn.outcome} />} />
            </dl>
          </div>
        </div>
        <ReplayRecords turn={turn} />
      </CardContent>
    </Card>
  )
}
