import { type ReactNode } from 'react'
import { motion } from 'framer-motion'
import {
  ArrowRight,
  CircleCheck,
  CircleSlash,
  CircleX,
  CornerDownLeft,
  Hourglass,
  KeyRound,
  Lock,
  Plus,
  Repeat,
  Server,
} from 'lucide-react'

import { cn } from '../ui'

import { formatLatency, formatTokenCount } from './insightsDisplayFormat'
import { ModelMark } from '../components/marks/BrandMarks.tsx'
import { MotionNumber } from '../components/marks/MotionNumber'
import { isOnPrem } from '../components/marks/brandMarks'
import { useInsightsConfig } from './insightsConfigFacts'
import { modelLabel, useModelLabels } from './insightsModelLabelSupport'
import {
  CACHE_TTL_SECONDS,
  STAGE_TITLES,
  stepText,
  type DecisionDetail,
  type MemoryDetail,
  type PolicyDetail,
  type QuestionDetail,
  type ReplayFact,
  type ReplayStage,
  type ResponseDetail,
  type SelectionDetail,
  type SignalsDetail,
  type StageId,
  type UpdateDetail,
  type UpstreamDetail,
} from './insightsSessionReplayModel'
import { STAGE_ICONS, TONE_COLOR, stageTimeText } from './insightsSessionReplayVisuals'

const words = (value: string) => value.replace(/[_-]+/g, ' ')
const percent = (p: number) => `${Math.round(p * 100)}%`
const usd = (value: number) => (Math.abs(value) < 0.01 ? value.toFixed(4) : value.toFixed(3))

function Section({
  title,
  children,
  className,
}: {
  title: string
  children: ReactNode
  className?: string
}) {
  return (
    <section className={cn('flex min-w-0 flex-col gap-2', className)}>
      <h4 className="text-[11px] font-medium uppercase tracking-wide text-subtle-foreground">
        {title}
      </h4>
      {children}
    </section>
  )
}

function Chip({
  children,
  tone = 'neutral',
  mono = false,
  title,
}: {
  children: ReactNode
  tone?: 'neutral' | 'positive' | 'warning' | 'negative' | 'accent' | 'brand'
  mono?: boolean
  title?: string
}) {
  return (
    <span
      title={title}
      className={cn(
        'inline-flex max-w-full items-center gap-1 truncate rounded-md border px-1.5 py-0.5 text-[11.5px] leading-4',
        mono && 'font-mono text-[11px]',
        tone === 'neutral' && 'border-border bg-surface-subtle text-muted-foreground',
        tone === 'positive' && 'border-success/30 bg-success-soft text-success-foreground',
        tone === 'warning' && 'border-warning/35 bg-warning-soft text-warning-foreground',
        tone === 'negative' &&
          'border-destructive/30 bg-destructive-soft text-destructive-foreground',
        tone === 'accent' && 'border-chart-3/30 bg-chart-3/10 text-chart-3',
        tone === 'brand' && 'border-primary/30 bg-primary-soft text-primary-soft-foreground',
      )}
    >
      {children}
    </span>
  )
}

/** Every field the stage read, as label and value. */
function Facts({ facts }: { facts: ReplayFact[] }) {
  if (!facts.length) return null
  return (
    <dl className="grid grid-cols-[minmax(0,auto)_minmax(0,1fr)] gap-x-4 gap-y-1 text-[12px]">
      {facts.map((fact, index) => (
        <div key={`${fact.label}-${index}`} className="contents">
          <dt className="truncate text-subtle-foreground">{fact.label}</dt>
          <dd
            className={cn(
              'min-w-0 truncate text-foreground',
              fact.mono && 'font-mono text-[11.5px]',
            )}
            title={fact.value}
          >
            {fact.value}
          </dd>
        </div>
      ))}
    </dl>
  )
}

/**
 * A model as the replay names it: its vendor's mark, from the shared marks,
 * beside the label the Router's configuration gives it, and the on-prem sign
 * where the configuration serves it on premises.
 */
export function ReplayModel({
  name,
  fallback = '—',
  size = 14,
  className,
}: {
  name?: string
  fallback?: string
  size?: number
  className?: string
}) {
  const labels = useModelLabels()
  // the Requests page's configuration facts already hold each model's provider
  const { modelProviders } = useInsightsConfig()
  const onPrem = Boolean(name) && isOnPrem(name ?? '', modelProviders)
  if (!name) return <span className="text-subtle-foreground">{fallback}</span>
  const label = modelLabel(labels, name)
  return (
    <span
      className={cn('inline-flex min-w-0 items-center gap-1.5', className)}
      title={label === name ? name : `${label} · configured as ${name}`}
    >
      <ModelMark model={name} size={size} />
      <span className="truncate">{label}</span>
      {onPrem ? (
        <Server aria-label="On-prem" role="img" className="size-3 shrink-0 text-muted-foreground" />
      ) : null}
    </span>
  )
}

const appear = (reduced: boolean, index = 0) =>
  reduced
    ? {}
    : {
        initial: { opacity: 0, y: 4 },
        animate: { opacity: 1, y: 0 },
        transition: { delay: index * 0.08, duration: 0.28, ease: [0.16, 1, 0.3, 1] as const },
      }

// ---------------------------------------------------------------- stages

function MemoryBody({ detail, reduced }: { detail: MemoryDetail; reduced: boolean }) {
  const source = {
    harness: { text: 'Harness session id', tone: 'brand' as const },
    'router-keyed': { text: 'Router-keyed', tone: 'neutral' as const },
    synthesized: { text: 'Synthesized identity', tone: 'accent' as const },
    unknown: { text: 'Identity unknown', tone: 'neutral' as const },
  }[detail.identity.source]
  return (
    <div className="flex flex-wrap items-center gap-2">
      <motion.span {...appear(reduced, 0)}>
        <Chip tone={source.tone}>
          <KeyRound className="size-3" aria-hidden />
          {source.text}
        </Chip>
      </motion.span>
      {detail.phase ? (
        <motion.span {...appear(reduced, 1)}>
          <Chip>{words(detail.phase)}</Chip>
        </motion.span>
      ) : null}
      {detail.held ? (
        <motion.span
          {...appear(reduced, 2)}
          className="inline-flex items-center gap-1.5 text-[12px]"
        >
          <span className="text-subtle-foreground">holds</span>
          <ReplayModel name={detail.held.model} className="font-medium" />
          {detail.held.effort ? <Chip mono>{detail.held.effort}</Chip> : null}
        </motion.span>
      ) : null}
      {detail.instruction !== undefined ? (
        <motion.span {...appear(reduced, 3)}>
          <Chip tone="brand">instruction #{detail.instruction}</Chip>
        </motion.span>
      ) : null}
    </div>
  )
}

const QUESTION_ICON = {
  answered: CircleCheck,
  timeout: Hourglass,
  failed: CircleX,
  skipped: CircleSlash,
}

function QuestionRow({
  question,
  index,
  reduced,
}: {
  question: QuestionDetail
  index: number
  reduced: boolean
}) {
  const Icon = QUESTION_ICON[question.state]
  const tone =
    question.state === 'answered'
      ? 'text-success'
      : question.state === 'timeout'
        ? 'text-warning'
        : question.state === 'failed'
          ? 'text-destructive'
          : 'text-subtle-foreground'
  const spread = question.options.map((option) => `${option.key} ${percent(option.p)}`).join(' · ')
  return (
    <motion.li
      {...appear(reduced, index)}
      className="grid grid-cols-[minmax(0,9.5rem)_minmax(0,1fr)_minmax(0,7.5rem)] items-center gap-3 text-[12px]"
      data-question={question.rule}
      data-question-state={question.state}
    >
      <span className="flex min-w-0 items-center gap-1.5">
        <Icon className={cn('size-3.5 shrink-0', tone)} aria-hidden />
        <span className="truncate font-mono text-[11.5px] text-foreground">{question.rule}</span>
      </span>
      {question.state === 'answered' ? (
        <span
          className="flex h-2 w-full gap-px overflow-hidden rounded-full bg-muted"
          role="img"
          aria-label={spread}
          title={spread}
        >
          {question.options.map((option, at) => (
            <motion.span
              key={option.key}
              className={option.key === question.top?.key ? 'bg-chart-1' : 'bg-chart-8/35'}
              initial={reduced ? false : { flexBasis: '0%' }}
              animate={{ flexBasis: `${option.p * 100}%` }}
              transition={{
                delay: index * 0.08 + at * 0.03,
                duration: 0.6,
                ease: [0.16, 1, 0.3, 1],
              }}
              style={{ flexGrow: 0, flexShrink: 0 }}
            />
          ))}
        </span>
      ) : (
        <span className="truncate text-[11.5px] italic text-subtle-foreground">
          {question.state === 'skipped'
            ? `not asked${question.reason ? ` · ${words(question.reason)}` : ''}`
            : question.error
              ? words(question.error)
              : question.state}
        </span>
      )}
      <span className="truncate text-right font-mono text-[11.5px] tabular-nums">
        {question.top ? (
          <>
            <span className="text-foreground">{question.top.key}</span>{' '}
            <span className="text-muted-foreground">{percent(question.top.p)}</span>
          </>
        ) : (
          <span className="text-subtle-foreground">—</span>
        )}
      </span>
    </motion.li>
  )
}

function SignalsBody({ detail, reduced }: { detail: SignalsDetail; reduced: boolean }) {
  const evidence = detail.evidence
  return (
    <div className="flex flex-col gap-4">
      {detail.fallbackCause ? (
        <p className="flex items-center gap-1.5 rounded-md border border-warning/35 bg-warning-soft px-2 py-1 text-[12px] text-warning-foreground">
          <Hourglass className="size-3.5" aria-hidden />
          The decision model’s answers fell back: {words(detail.fallbackCause)}
        </p>
      ) : null}
      {detail.questions.length ? (
        <Section title={`Decision-model questions · ${detail.questions.length}`}>
          <ul className="flex flex-col gap-1.5">
            {detail.questions.map((question, index) => (
              <QuestionRow
                key={question.rule}
                question={question}
                index={index}
                reduced={reduced}
              />
            ))}
          </ul>
        </Section>
      ) : null}
      <div className="flex flex-wrap gap-x-8 gap-y-4">
        {detail.keywords.length ? (
          <Section title="Keyword cues">
            <div className="flex flex-wrap gap-1.5">
              {detail.keywords.map((keyword, index) => (
                <motion.span key={keyword} {...appear(reduced, index)}>
                  <Chip tone="brand" mono>
                    {keyword}
                  </Chip>
                </motion.span>
              ))}
            </div>
          </Section>
        ) : null}
        {evidence ? (
          <Section title="Deterministic evidence">
            <div className="flex flex-wrap gap-1.5">
              <Chip>tool results {evidence.tool_results ?? 0}</Chip>
              <Chip tone={evidence.tool_failures ? 'warning' : 'neutral'}>
                tool failures {evidence.tool_failures ?? 0}
              </Chip>
              {evidence.test ? (
                <Chip tone={evidence.test === 'fail' ? 'negative' : 'positive'}>
                  test {evidence.test}
                </Chip>
              ) : null}
              {evidence.retry ? <Chip tone="warning">retry</Chip> : null}
              {evidence.interrupt ? <Chip tone="warning">interrupt</Chip> : null}
              {evidence.p_warm !== undefined ? (
                <Chip mono>P(warm) {evidence.p_warm.toFixed(3)}</Chip>
              ) : null}
              {evidence.prefix_tokens ? (
                <Chip mono>prefix {formatTokenCount(evidence.prefix_tokens)}</Chip>
              ) : null}
            </div>
          </Section>
        ) : null}
        {detail.families.length ? (
          <Section title="Other signals">
            <div className="flex flex-wrap gap-1.5">
              {detail.families.flatMap((family) =>
                family.values.map((value) => (
                  <Chip key={`${family.family}:${value}`} mono>
                    {words(family.family)}: {value}
                  </Chip>
                )),
              )}
            </div>
          </Section>
        ) : null}
      </div>
    </div>
  )
}

function DecisionBody({ detail, reduced }: { detail: DecisionDetail; reduced: boolean }) {
  return (
    <div className="flex flex-wrap items-center gap-3">
      <motion.span {...appear(reduced)} className="inline-flex items-center gap-2">
        <span className="rounded-lg border border-primary/30 bg-primary-soft px-2.5 py-1 font-mono text-[13px] font-medium text-primary-soft-foreground">
          {detail.name ?? 'no decision'}
        </span>
        {detail.held ? (
          <Chip tone="accent">
            <Lock className="size-3" aria-hidden />
            held from its instruction
          </Chip>
        ) : null}
      </motion.span>
      {detail.confidence !== undefined ? (
        <span className="flex min-w-40 items-center gap-2 text-[12px] text-subtle-foreground">
          confidence
          <span className="h-1.5 w-24 overflow-hidden rounded-full bg-muted">
            <motion.span
              className="block h-full rounded-full bg-chart-1"
              initial={reduced ? false : { width: 0 }}
              animate={{ width: `${Math.min(1, Math.max(0, detail.confidence)) * 100}%` }}
              transition={{ duration: 0.6 }}
            />
          </span>
          <span className="font-mono tabular-nums text-foreground">
            {detail.confidence.toFixed(3)}
          </span>
        </span>
      ) : null}
    </div>
  )
}

const TERM_KEYS = ['quality', 'tokens', 'cache', 'latency', 'friction', 'hysteresis'] as const

function PolicyBody({ detail, reduced }: { detail: PolicyDetail; reduced: boolean }) {
  const best = Math.max(1e-9, ...detail.actions.map((action) => Math.abs(action.terms.u)))
  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2">
        {detail.mode ? (
          <Chip tone={detail.mode === 'apply' ? 'positive' : 'brand'}>
            <span className="font-semibold uppercase tracking-wide">{detail.mode}</span>
          </Chip>
        ) : null}
        {detail.applied !== undefined || detail.applyReason ? (
          <Chip tone={detail.applied ? 'positive' : 'neutral'}>
            {detail.applied
              ? 'applied'
              : `not applied${detail.applyReason ? ` · ${words(detail.applyReason)}` : ''}`}
          </Chip>
        ) : null}
        {detail.chosen ? (
          <span className="text-[12px] text-muted-foreground">
            chose <span className="font-medium text-foreground">{words(detail.chosen)}</span>
            {detail.runnerUp ? <> over {words(detail.runnerUp)}</> : null}
            {detail.margin !== undefined ? (
              <>
                {' '}
                by <span className="font-mono text-foreground">${usd(detail.margin)}</span>
              </>
            ) : null}
          </span>
        ) : null}
        {detail.rule ? <Chip tone="accent">rule {words(detail.rule)}</Chip> : null}
        {detail.protection.action && detail.protection.action !== 'none' ? (
          <Chip tone={detail.protection.action === 'hard_lock' ? 'accent' : 'neutral'}>
            {detail.protection.action === 'hard_lock' ? (
              <Lock className="size-3" aria-hidden />
            ) : null}
            {words(detail.protection.action)}
            {detail.protection.hardLock ? ` · ${words(detail.protection.hardLock)}` : ''}
          </Chip>
        ) : null}
      </div>
      {detail.actions.length ? (
        <Section title="Utility of each action, in USD">
          <div className="overflow-x-auto">
            <table
              className="w-full min-w-[560px] text-[11.5px]"
              aria-label="Session policy utilities"
            >
              <thead className="text-left text-subtle-foreground">
                <tr>
                  <th className="py-1 pr-3 font-medium">Action</th>
                  <th className="py-1 pr-3 font-medium">Step</th>
                  <th className="w-40 py-1 pr-3 font-medium">U</th>
                  {TERM_KEYS.map((key) => (
                    <th key={key} className="py-1 pr-2 text-right font-medium">
                      {key}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {detail.actions.map((action, index) => {
                  const chosen = action.action === detail.chosen
                  return (
                    <motion.tr
                      key={action.action}
                      {...appear(reduced, index)}
                      className={cn('border-t border-border/70', chosen && 'bg-primary-soft/60')}
                      data-action={action.action}
                    >
                      <td className="py-1 pr-3 font-medium text-foreground">
                        {words(action.action)}
                        {chosen ? <span className="ml-1 text-primary">●</span> : null}
                      </td>
                      <td className="max-w-48 truncate py-1 pr-3 font-mono text-muted-foreground">
                        {action.step ? stepText(action.step) : '—'}
                      </td>
                      <td className="py-1 pr-3">
                        <span className="flex items-center gap-2">
                          <span className="h-1.5 w-20 overflow-hidden rounded-full bg-muted">
                            <motion.span
                              className={cn(
                                'block h-full rounded-full',
                                action.terms.u >= 0 ? 'bg-chart-6' : 'bg-chart-5',
                              )}
                              initial={reduced ? false : { width: 0 }}
                              animate={{ width: `${(Math.abs(action.terms.u) / best) * 100}%` }}
                              transition={{ delay: index * 0.08, duration: 0.6 }}
                            />
                          </span>
                          <span className="font-mono tabular-nums">
                            {action.terms.u.toFixed(4)}
                          </span>
                        </span>
                      </td>
                      {TERM_KEYS.map((key) => (
                        <td
                          key={key}
                          className="py-1 pr-2 text-right font-mono tabular-nums text-muted-foreground"
                        >
                          {action.terms[key].toFixed(4)}
                        </td>
                      ))}
                    </motion.tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </Section>
      ) : null}
      {detail.gate ? (
        <Section title={`Fresh gate · ${detail.gate.mode}`}>
          <div className="flex flex-wrap items-center gap-2 text-[12px]">
            <Chip tone={detail.gate.code ? 'brand' : 'neutral'}>
              {detail.gate.code ? 'coding work' : 'not coding work'} ·{' '}
              {words(detail.gate.type_source)}
            </Chip>
            <Chip mono>P(code) {detail.gate.p_code.toFixed(3)}</Chip>
            <span className="flex items-center gap-2 text-subtle-foreground">
              score
              <span className="relative h-1.5 w-28 rounded-full bg-muted">
                <span
                  className={cn(
                    'absolute inset-y-0 left-0 rounded-full',
                    detail.gate.pass ? 'bg-chart-6' : 'bg-chart-8',
                  )}
                  style={{
                    width: `${Math.min(1, Math.max(0, (detail.gate.score + 1) / 2)) * 100}%`,
                  }}
                />
                <span
                  className="absolute -top-1 h-3.5 w-px bg-foreground"
                  style={{
                    left: `${Math.min(1, Math.max(0, (detail.gate.threshold + 1) / 2)) * 100}%`,
                  }}
                  title={`threshold ${detail.gate.threshold}`}
                />
              </span>
              <span className="font-mono tabular-nums text-foreground">
                {detail.gate.score.toFixed(4)} / {detail.gate.threshold.toFixed(4)}
              </span>
            </span>
            <Chip tone={detail.gate.pass ? 'positive' : 'neutral'}>
              {detail.gate.pass ? 'pass' : 'no pass'}
            </Chip>
            {detail.gate.model ? <ReplayModel name={detail.gate.model} /> : null}
            {detail.gate.applied !== undefined ? (
              <Chip tone={detail.gate.applied ? 'positive' : 'neutral'}>
                {detail.gate.applied
                  ? 'applied'
                  : `not applied${detail.gate.reason ? ` · ${words(detail.gate.reason)}` : ''}`}
              </Chip>
            ) : null}
          </div>
        </Section>
      ) : null}
    </div>
  )
}

function SelectionBody({ detail, reduced }: { detail: SelectionDetail; reduced: boolean }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2.5 text-[13px]">
        {detail.previous && detail.switched ? (
          <>
            <motion.span {...appear(reduced, 0)} className="opacity-70">
              <ReplayModel name={detail.previous} />
            </motion.span>
            <motion.span {...appear(reduced, 1)}>
              <ArrowRight className="size-4 text-chart-3" aria-label="switched to" />
            </motion.span>
          </>
        ) : null}
        <motion.span {...appear(reduced, 2)} className="font-medium">
          <ReplayModel name={detail.model} fallback="no model" size={16} />
        </motion.span>
        {detail.effort ? (
          <Chip
            mono
            title={detail.effortSource ? `effort from ${words(detail.effortSource)}` : undefined}
          >
            effort {detail.effort}
          </Chip>
        ) : null}
        {detail.method ? <Chip tone="brand">{words(detail.method)}</Chip> : null}
        {detail.ladderMove ? <Chip tone="accent">ladder {words(detail.ladderMove)}</Chip> : null}
        {!detail.switched && detail.previous ? <Chip>stays on its model</Chip> : null}
      </div>
      {detail.moved ? (
        <p className="flex flex-wrap items-center gap-1.5 rounded-md border border-warning/35 bg-warning-soft px-2 py-1 text-[12px] text-warning-foreground">
          <Repeat className="size-3.5" aria-hidden />
          Failover moved the selection off {detail.moved.vendor}:{' '}
          <span className="font-mono">{detail.moved.from}</span> →{' '}
          <span className="font-mono">{detail.moved.to}</span>
        </p>
      ) : null}
      {detail.candidates.length ? (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] uppercase tracking-wide text-subtle-foreground">
            candidates
          </span>
          {detail.candidates.map((candidate) => (
            <Chip key={candidate} mono tone={candidate === detail.model ? 'brand' : 'neutral'}>
              {candidate}
            </Chip>
          ))}
        </div>
      ) : null}
    </div>
  )
}

function UpstreamBody({ detail, reduced }: { detail: UpstreamDetail; reduced: boolean }) {
  const longest = Math.max(1, ...detail.attempts.map((attempt) => attempt.ms ?? detail.ms ?? 1))
  return (
    <div className="flex flex-col gap-3">
      <ol className="flex flex-col gap-1.5" aria-label="Upstream attempts">
        {detail.attempts.map((attempt, index) => {
          const ok = attempt.status > 0 && attempt.status < 400
          const ms = attempt.ms ?? (detail.attempts.length === 1 ? detail.ms : undefined)
          return (
            <motion.li
              key={`${attempt.ordinal}-${attempt.model}`}
              {...appear(reduced, index)}
              className="grid grid-cols-[1.25rem_minmax(0,14rem)_minmax(0,1fr)_auto] items-center gap-2.5 text-[12px]"
              data-attempt={attempt.ordinal}
              data-attempt-status={attempt.status}
            >
              <span className="font-mono text-[11px] text-subtle-foreground">
                #{attempt.ordinal}
              </span>
              <span className="flex min-w-0 flex-col">
                <ReplayModel name={attempt.model} />
                {attempt.publisher || attempt.backend ? (
                  <span className="truncate text-[10.5px] text-subtle-foreground">
                    {[attempt.publisher, attempt.backend].filter(Boolean).join(' · ')}
                  </span>
                ) : null}
              </span>
              <span className="h-2 w-full overflow-hidden rounded-full bg-muted">
                <motion.span
                  className={cn('block h-full rounded-full', ok ? 'bg-chart-6' : 'bg-destructive')}
                  initial={reduced ? false : { width: 0 }}
                  animate={{ width: `${Math.max(2, ((ms ?? longest) / longest) * 100)}%` }}
                  transition={{ delay: index * 0.25, duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
                />
              </span>
              <span className="flex items-center gap-1.5 font-mono text-[11px] tabular-nums">
                <span
                  className={cn(
                    'rounded px-1 py-px',
                    ok
                      ? 'bg-success-soft text-success-foreground'
                      : 'bg-destructive-soft text-destructive-foreground',
                  )}
                >
                  {attempt.status || 'no reply'}
                </span>
                {attempt.retry ? <span className="text-chart-3">same-model retry</span> : null}
                {attempt.trigger ? (
                  <span className="text-subtle-foreground">{words(attempt.trigger)}</span>
                ) : null}
                <span className="text-muted-foreground">
                  {ms !== undefined ? formatLatency(ms) : '—'}
                </span>
                {attempt.served ? (
                  <CircleCheck className="size-3.5 text-success" aria-label="served the answer" />
                ) : null}
              </span>
            </motion.li>
          )
        })}
      </ol>
      {detail.anchor ? (
        <p className="flex flex-wrap items-center gap-1.5 text-[12px] text-muted-foreground">
          <Chip tone="accent">anchor kept</Chip>
          the session returns to
          <ReplayModel name={detail.anchor.model} />
          {detail.anchor.effort ? <Chip mono>{detail.anchor.effort}</Chip> : null}
          once its vendor cools down
          {detail.servedByFallback ? (
            <>
              ; this answer came from <ReplayModel name={detail.servedByFallback} />
            </>
          ) : null}
        </p>
      ) : null}
      {detail.avoided.length || detail.reordered ? (
        <div className="flex flex-wrap items-center gap-1.5">
          {detail.reordered ? <Chip tone="warning">fallback tried other vendors first</Chip> : null}
          {detail.avoided.map((avoid) => (
            <Chip key={avoid.vendor} tone="warning" mono>
              keeps off {avoid.vendor}
              {avoid.status ? ` after ${avoid.status}` : ''} until{' '}
              {new Date(avoid.until * 1000).toLocaleTimeString()}
            </Chip>
          ))}
        </div>
      ) : null}
    </div>
  )
}

const TOKEN_PARTS = [
  { key: 'uncached', label: 'uncached input', className: 'bg-chart-1' },
  { key: 'read', label: 'cache read', className: 'bg-chart-6' },
  { key: 'write', label: 'cache write', className: 'bg-chart-7' },
  { key: 'output', label: 'output', className: 'bg-chart-3' },
] as const

function ResponseBody({ detail, reduced }: { detail: ResponseDetail; reduced: boolean }) {
  const read = detail.cacheRead ?? 0
  const write = detail.cacheWrite ?? 0
  const uncached =
    detail.providerCache?.uncached_input.tokens ?? Math.max(0, (detail.prompt ?? 0) - read - write)
  const parts = { uncached, read, write, output: detail.completion ?? 0 }
  const total = Math.max(1, uncached + read + write + parts.output)
  return (
    <div className="flex flex-col gap-3">
      <div
        className="flex h-3 w-full overflow-hidden rounded-full bg-muted"
        role="img"
        aria-label="Token split"
      >
        {TOKEN_PARTS.map((part, index) => (
          <motion.span
            key={part.key}
            className={part.className}
            initial={reduced ? false : { flexBasis: '0%' }}
            animate={{ flexBasis: `${(parts[part.key] / total) * 100}%` }}
            transition={{ delay: index * 0.12, duration: 0.7, ease: [0.16, 1, 0.3, 1] }}
            style={{ flexGrow: 0, flexShrink: 0 }}
          />
        ))}
      </div>
      <div className="flex flex-wrap gap-x-5 gap-y-1.5 text-[12px]">
        {TOKEN_PARTS.map((part) => (
          <span key={part.key} className="flex items-center gap-1.5">
            <span className={cn('size-2 rounded-sm', part.className)} aria-hidden />
            <span className="text-subtle-foreground">{part.label}</span>
            <span className="font-mono text-foreground">
              <MotionNumber
                value={parts[part.key]}
                format={(value) => Math.round(value).toLocaleString()}
              />
            </span>
          </span>
        ))}
        {detail.cost !== undefined ? (
          <span className="flex items-center gap-1.5">
            <span className="text-subtle-foreground">cost</span>
            <span className="font-mono text-foreground">
              <MotionNumber value={detail.cost} format={(value) => value.toFixed(6)} />{' '}
              {detail.currency}
            </span>
          </span>
        ) : null}
      </div>
    </div>
  )
}

const MOVE_ICON = { opened: Plus, continued: ArrowRight, returned: CornerDownLeft }

function UpdateBody({ detail, reduced }: { detail: UpdateDetail; reduced: boolean }) {
  const Move = detail.segmentMove ? MOVE_ICON[detail.segmentMove] : null
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2 text-[12px]">
        {detail.segment !== undefined ? (
          <motion.span {...appear(reduced, 0)}>
            <Chip tone="accent">
              {Move ? <Move className="size-3" aria-hidden /> : null}
              segment {detail.segment} · {detail.segmentMove}
            </Chip>
          </motion.span>
        ) : null}
        {detail.instruction !== undefined ? (
          <Chip tone="brand">instruction #{detail.instruction}</Chip>
        ) : null}
        {detail.kind === 'tool' ? <Chip>tool results counted on the open instruction</Chip> : null}
        {detail.served ? (
          <span className="inline-flex items-center gap-1.5">
            <span className="text-subtle-foreground">served</span>
            <ReplayModel name={detail.served.model} />
            {detail.served.effort ? <Chip mono>{detail.served.effort}</Chip> : null}
          </span>
        ) : null}
        {detail.failedOver ? <Chip tone="warning">by failover</Chip> : null}
        {detail.pWarm !== undefined ? <Chip mono>P(warm) {detail.pWarm.toFixed(3)}</Chip> : null}
      </div>
      {detail.warm.length ? (
        <Section title={`Served in the last ${CACHE_TTL_SECONDS / 60} min (prompt cache)`}>
          <ul className="flex flex-col gap-1">
            {detail.warm.map((one, index) => (
              <motion.li
                key={one.model}
                {...appear(reduced, index)}
                className="grid grid-cols-[minmax(0,14rem)_minmax(0,1fr)_4.5rem] items-center gap-2.5 text-[12px]"
              >
                <ReplayModel name={one.model} />
                <span className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                  <span
                    className="block h-full rounded-full bg-chart-7"
                    style={{
                      width: `${Math.max(3, (1 - one.ageSeconds / CACHE_TTL_SECONDS) * 100)}%`,
                    }}
                  />
                </span>
                <span className="text-right font-mono text-[11px] tabular-nums text-muted-foreground">
                  {Math.round(one.ageSeconds)} s ago
                </span>
              </motion.li>
            ))}
          </ul>
        </Section>
      ) : null}
    </div>
  )
}

function Body({ stage, reduced }: { stage: ReplayStage; reduced: boolean }) {
  switch (stage.id) {
    case 'memory':
      return <MemoryBody detail={(stage as ReplayStage<'memory'>).detail} reduced={reduced} />
    case 'signals':
      return <SignalsBody detail={(stage as ReplayStage<'signals'>).detail} reduced={reduced} />
    case 'decision':
      return <DecisionBody detail={(stage as ReplayStage<'decision'>).detail} reduced={reduced} />
    case 'policy':
      return <PolicyBody detail={(stage as ReplayStage<'policy'>).detail} reduced={reduced} />
    case 'selection':
      return <SelectionBody detail={(stage as ReplayStage<'selection'>).detail} reduced={reduced} />
    case 'upstream':
      return <UpstreamBody detail={(stage as ReplayStage<'upstream'>).detail} reduced={reduced} />
    case 'response':
      return <ResponseBody detail={(stage as ReplayStage<'response'>).detail} reduced={reduced} />
    case 'update':
      return <UpdateBody detail={(stage as ReplayStage<'update'>).detail} reduced={reduced} />
  }
}

export interface WaterfallRow {
  id: StageId
  start: number
  end: number
}

/**
 * Where the request's time went, as the Router recorded it: each stage on one
 * axis from the first to start to the last to end, in ms from the record's
 * timestamp, which the Router takes after routing. A stage too short to see
 * keeps a sliver and its exact time beside it.
 */
function StageWaterfall({ rows, current }: { rows: WaterfallRow[]; current: StageId }) {
  const min = Math.min(...rows.map((row) => row.start))
  const max = Math.max(...rows.map((row) => row.end))
  const span = Math.max(1e-6, max - min)
  return (
    <ol className="flex flex-col gap-0.5" aria-label="Stage times">
      {rows.map((row) => (
        <li
          key={row.id}
          className={cn(
            'grid grid-cols-[7.5rem_minmax(0,1fr)_5rem] items-center gap-2 text-[11px]',
            row.id === current ? 'text-foreground' : 'text-subtle-foreground',
          )}
          data-waterfall={row.id}
        >
          <span className="truncate">{STAGE_TITLES[row.id]}</span>
          <span className="relative h-2 rounded-full bg-muted">
            <span
              className={cn(
                'absolute inset-y-0 rounded-full',
                row.id === current ? 'bg-primary' : 'bg-chart-8/60',
              )}
              style={{
                left: `${((row.start - min) / span) * 100}%`,
                width: `max(3px, ${((row.end - row.start) / span) * 100}%)`,
              }}
            />
          </span>
          <span className="text-right font-mono tabular-nums">
            {row.end - row.start < 1
              ? `${(row.end - row.start).toFixed(3)}ms`
              : formatLatency(row.end - row.start)}
          </span>
        </li>
      ))}
    </ol>
  )
}

/** One stage of the request in full: what the Router did there, and every field it read. */
export default function InsightsSessionReplayDetail({
  stage,
  id,
  following,
  reduced,
  waterfall = [],
}: {
  stage: ReplayStage | undefined
  id: StageId
  /** The panel follows the packet; otherwise a person chose the stage. */
  following: boolean
  reduced: boolean
  /** The request's recorded stage times; empty before the Router records them. */
  waterfall?: WaterfallRow[]
}) {
  const Icon = STAGE_ICONS[id]
  const time = stageTimeText(stage)
  const ran = stage?.state === 'ran'
  return (
    <div className="flex flex-col gap-3" aria-live={following ? 'off' : 'polite'}>
      <div className="flex flex-wrap items-center gap-2">
        <span
          className="grid size-7 place-items-center rounded-lg"
          style={{
            background:
              ran && stage
                ? `color-mix(in oklab, ${TONE_COLOR[stage.tone]} 16%, transparent)`
                : 'var(--muted)',
            color: ran && stage ? TONE_COLOR[stage.tone] : 'var(--subtle-foreground)',
          }}
        >
          <Icon className="size-4" aria-hidden />
        </span>
        <h3 className="text-[14px] font-semibold">{STAGE_TITLES[id]}</h3>
        <span className="text-[12.5px] text-muted-foreground">{stage?.headline}</span>
        {time ? (
          <span className="ml-auto font-mono text-[11.5px] tabular-nums text-subtle-foreground">
            {time}
          </span>
        ) : null}
      </div>
      {waterfall.length > 1 ? <StageWaterfall rows={waterfall} current={id} /> : null}
      {stage && stage.state !== 'ran' && stage.why ? (
        <p className="text-[12.5px] italic text-subtle-foreground">{stage.why}</p>
      ) : null}
      {stage && stage.state === 'ran' ? <Body stage={stage} reduced={reduced} /> : null}
      {stage?.facts.length ? (
        <details
          className="group rounded-lg border border-border bg-surface-subtle/60 px-3 py-2"
          open={!following}
        >
          <summary className="cursor-pointer text-[11.5px] text-subtle-foreground">
            Every field this stage read ({stage.facts.length})
          </summary>
          <div className="pt-2">
            <Facts facts={stage.facts} />
          </div>
        </details>
      ) : null}
    </div>
  )
}
