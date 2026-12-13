import { createElement, useId, type ReactNode } from 'react'
import { Braces, Server } from 'lucide-react'

import { cn } from '../ui'
import { harnessInfo } from './insightsHarness'
import {
  MARKS,
  MARK_TILE,
  harnessMark,
  harnessName,
  markProps,
  modelVendor,
  monogram,
  vendorTitle,
  type MarkId,
  type MarkNode,
} from './routingMemoryBrands'
import { useOnPrem } from './routingMemoryProviders'

function drawNodes(nodes: MarkNode[], suffix: string): ReactNode[] {
  return nodes.map((node, index) =>
    createElement(
      node.tag,
      { key: index, ...markProps(node.attrs, suffix) },
      ...drawNodes(node.children, suffix),
    ),
  )
}

interface PlacedProps {
  size?: number
  /** Names the mark for assistive technology; without it the mark is decorative. */
  label?: string
  className?: string
  /** Position inside a chart's SVG. */
  x?: number
  y?: number
}

const a11y = (label?: string) =>
  label ? { role: 'img' as const, 'aria-label': label } : { 'aria-hidden': true }

/** A brand mark as inline SVG, unaltered; it draws in HTML and inside a chart alike. */
export function BrandMark({
  mark,
  size = 16,
  label,
  className,
  x,
  y,
}: PlacedProps & { mark: MarkId }) {
  const suffix = useId().replace(/[^a-zA-Z0-9]/g, '')
  const { viewBox, paint, nodes, mono } = MARKS[mark]
  const tile = MARK_TILE[mark]
  const body = drawNodes(nodes, suffix)
  return (
    <svg
      x={x}
      y={y}
      width={size}
      height={size}
      viewBox={viewBox}
      className={cn('shrink-0', mono && 'text-black dark:text-white', className)}
      {...markProps(paint, suffix)}
      {...a11y(label)}
    >
      {label ? <title>{label}</title> : null}
      {tile ? (
        <>
          <rect
            x={0.5}
            y={0.5}
            width={23}
            height={23}
            rx={5.5}
            fill={tile}
            stroke="#ffffff"
            strokeOpacity={0.22}
          />
          <g transform="translate(3.5 3.5) scale(0.708)">{body}</g>
        </>
      ) : (
        body
      )}
    </svg>
  )
}

/** A letter badge for a model or harness without a mark. */
export function Monogram({
  text,
  size = 16,
  label,
  className,
  x,
  y,
}: PlacedProps & { text: string }) {
  return (
    <svg
      x={x}
      y={y}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      className={cn('shrink-0', className)}
      {...a11y(label)}
    >
      {label ? <title>{label}</title> : null}
      <rect
        x={0.5}
        y={0.5}
        width={23}
        height={23}
        rx={6}
        className="fill-muted stroke-border-strong"
      />
      <text
        x={12}
        y={16.5}
        textAnchor="middle"
        fontSize={13}
        fontWeight={650}
        className="fill-muted-foreground"
      >
        {text}
      </text>
    </svg>
  )
}

/** A plain API client: no harness named itself. */
export function ApiClientMark({ size = 16, label, className, x, y }: PlacedProps) {
  return (
    <svg
      x={x}
      y={y}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      className={cn('shrink-0', className)}
      {...a11y(label)}
    >
      {label ? <title>{label}</title> : null}
      <rect
        x={0.5}
        y={0.5}
        width={23}
        height={23}
        rx={6}
        className="fill-muted stroke-border-strong"
      />
      <Braces
        x={5}
        y={5}
        width={14}
        height={14}
        strokeWidth={2.2}
        className="text-muted-foreground"
      />
    </svg>
  )
}

/**
 * A harness's mark: inline for the harnesses the Router identifies, the
 * dashboard's registry logo for the others, and a monogram for one it does not
 * know. `inChart` keeps it to SVG elements.
 */
export function HarnessMark({
  harness,
  inChart = false,
  ...placed
}: PlacedProps & { harness: string | null | undefined; inChart?: boolean }) {
  const mark = harnessMark(harness)
  if (mark) return <BrandMark mark={mark} {...placed} />
  const info = harnessInfo(harness)
  if (!info) return <ApiClientMark {...placed} />
  if (info.logo && !inChart) {
    const size = placed.size ?? 16
    return (
      <img
        src={info.logo}
        alt={placed.label ?? ''}
        width={size}
        height={size}
        className={cn(
          'shrink-0 object-contain',
          info.monochrome && 'dark:invert',
          placed.className,
        )}
        style={{ width: size, height: size }}
      />
    )
  }
  return <Monogram text={monogram(info.label)} {...placed} />
}

/** A model's vendor mark, from what its own name says; a monogram when it names no vendor. */
export function ModelMark({ model, ...placed }: PlacedProps & { model: string }) {
  const vendor = modelVendor(model)
  if (vendor) return <BrandMark mark={vendor.mark} {...placed} />
  return <Monogram text={monogram(model)} {...placed} />
}

export function HarnessLabel({
  harness,
  size = 16,
  className,
}: {
  harness: string | null | undefined
  size?: number
  className?: string
}) {
  return (
    <span className={cn('inline-flex min-w-0 items-center gap-1.5', className)}>
      <HarnessMark harness={harness} size={size} />
      <span className="truncate">{harnessName(harness)}</span>
    </span>
  )
}

/** A held memory's dot; its pulse animates transform and opacity only, so it never repaints. */
export function LiveDot({ live, className }: { live: boolean; className?: string }) {
  return (
    <span className={cn('relative inline-flex size-2 shrink-0', className)}>
      {live ? (
        <span
          aria-hidden="true"
          className="absolute inline-flex size-full animate-ping rounded-full bg-success opacity-60 [animation-duration:1.8s]"
        />
      ) : null}
      <span
        aria-hidden="true"
        className={cn(
          'relative inline-flex size-2 rounded-full',
          live ? 'bg-success' : 'bg-subtle-foreground',
        )}
      />
    </span>
  )
}

export function OnPremBadge({ className }: { className?: string }) {
  return (
    <span
      title="Served from an engine run on premises, as the Router configuration names its provider"
      className={cn(
        'inline-flex shrink-0 items-center gap-1 rounded-full border border-border-strong bg-surface-subtle px-1.5 py-px text-[10px] font-medium leading-4 text-muted-foreground',
        className,
      )}
    >
      <Server aria-hidden="true" className="size-2.5" strokeWidth={2.2} />
      On-prem
    </span>
  )
}

/** A model with its vendor mark, and the on-prem badge when the configuration serves it on premises. */
export function ModelLabel({
  model,
  effort,
  size = 14,
  compact = false,
  className,
}: {
  model: string
  effort?: string | null
  size?: number
  /** Marks on-prem with an icon instead of the badge, for tight cells. */
  compact?: boolean
  className?: string
}) {
  const onPrem = useOnPrem(model)
  return (
    <span
      className={cn('inline-flex min-w-0 items-center gap-1.5', className)}
      title={onPrem ? `${vendorTitle(model)} · on-prem` : vendorTitle(model)}
    >
      <ModelMark model={model} size={size} />
      <span className="truncate">
        {model}
        {effort ? <span className="text-muted-foreground"> · {effort}</span> : null}
      </span>
      {onPrem && compact ? (
        <Server
          aria-label="On-prem"
          role="img"
          className="size-3 shrink-0 text-muted-foreground"
          strokeWidth={2.2}
        />
      ) : onPrem ? (
        <OnPremBadge />
      ) : null}
    </span>
  )
}
