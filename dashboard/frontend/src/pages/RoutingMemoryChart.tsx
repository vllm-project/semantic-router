import { useState, type ReactNode, type RefObject } from 'react'
import type { LucideIcon } from 'lucide-react'
import { FileCode2, ImageDown } from 'lucide-react'

import {
  Button,
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  IconTile,
  cn,
  toast,
  type Tone,
} from '../ui'
import { exportChart } from './routingMemoryExport'

/** A card holding one chart, with PNG and SVG export of the chart's SVG. */
export function ChartFrame({
  title,
  icon,
  tone = 'blue',
  description,
  scope,
  svgRef,
  legend,
  className,
  children,
}: {
  title: string
  icon?: LucideIcon
  tone?: Tone
  description?: ReactNode
  scope: string
  svgRef: RefObject<SVGSVGElement>
  legend?: ReactNode
  className?: string
  children: ReactNode
}) {
  const [busy, setBusy] = useState(false)
  const download = async (format: 'svg' | 'png') => {
    const svg = svgRef.current
    if (!svg) return
    setBusy(true)
    try {
      await exportChart(svg, title, scope, format)
    } catch (error) {
      toast.error(error instanceof Error ? error.message : 'The chart could not be exported.')
    } finally {
      setBusy(false)
    }
  }
  return (
    <Card data-chart-surface className={cn('gap-3', className)}>
      <CardHeader>
        <CardTitle className="flex items-center gap-2.5">
          {icon ? <IconTile icon={icon} tone={tone} size="xs" /> : null}
          {title}
        </CardTitle>
        {description ? <CardDescription>{description}</CardDescription> : null}
        <CardAction className="flex gap-1">
          <Button
            type="button"
            variant="ghost"
            size="icon-xs"
            disabled={busy}
            aria-label={`Download ${title} as PNG`}
            title="Download PNG"
            onClick={() => void download('png')}
          >
            <ImageDown aria-hidden="true" />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon-xs"
            disabled={busy}
            aria-label={`Download ${title} as SVG`}
            title="Download SVG"
            onClick={() => void download('svg')}
          >
            <FileCode2 aria-hidden="true" />
          </Button>
        </CardAction>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        {legend ? (
          <div className="flex flex-wrap gap-x-6 gap-y-2 text-xs text-muted-foreground">
            {legend}
          </div>
        ) : null}
        {children}
      </CardContent>
    </Card>
  )
}

/** A titled run of legend entries. */
export function LegendGroup({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
      <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-subtle-foreground">
        {title}
      </span>
      {children}
    </div>
  )
}

export function LegendSwatch({
  color,
  label,
  icon: Icon,
  dashed,
  title,
}: {
  color?: string
  label: ReactNode
  /** Drawn in a disc of `color` when given, else on its own. */
  icon?: LucideIcon
  dashed?: boolean
  title?: string
}) {
  let mark: ReactNode
  if (Icon && color)
    mark = (
      <span
        aria-hidden="true"
        className="grid size-4 place-items-center rounded-full"
        style={{ background: color }}
      >
        <Icon className="size-2.5 text-white" strokeWidth={2.6} />
      </span>
    )
  else if (Icon)
    mark = <Icon aria-hidden="true" className="size-3.5 text-foreground/80" strokeWidth={2.2} />
  else
    mark = (
      <span
        aria-hidden="true"
        className="inline-block h-2.5 w-3.5 rounded-[3px]"
        style={dashed ? { border: `1.5px dashed ${color}` } : { background: color }}
      />
    )
  return (
    <span className="inline-flex items-center gap-1.5 text-foreground/80" title={title}>
      {mark}
      {label}
    </span>
  )
}

/** Exact values beside the pointer; it never takes the pointer itself. */
export function HoverTip({
  x,
  y,
  width,
  children,
}: {
  x: number
  y: number
  width: number
  children: ReactNode
}) {
  const left = x > width - 330 ? Math.max(0, x - 322) : x + 14
  // Moved by transform on a layer of its own, so following the pointer never repaints the chart under it.
  return (
    <div
      role="tooltip"
      className="pointer-events-none absolute left-0 top-0 z-10 will-change-transform"
      style={{
        transform: `translate3d(${Math.round(left)}px, ${Math.round(Math.max(0, y))}px, 0)`,
      }}
    >
      <div className="w-max min-w-52 max-w-80 rounded-xl border border-border bg-popover px-3 py-2.5 text-xs shadow-lg ring-1 ring-black/5 animate-in fade-in-0 zoom-in-95 dark:ring-white/5">
        {children}
      </div>
    </div>
  )
}

export function TipRow({
  label,
  value,
  color,
  icon: Icon,
  iconColor,
}: {
  label: ReactNode
  value: ReactNode
  color?: string
  icon?: LucideIcon
  iconColor?: string
}) {
  return (
    <div className="flex items-center justify-between gap-4 py-0.5">
      <span className="inline-flex items-center gap-1.5 text-muted-foreground">
        {Icon ? (
          <Icon
            aria-hidden="true"
            className="size-3"
            strokeWidth={2.2}
            style={iconColor ? { color: iconColor } : undefined}
          />
        ) : color ? (
          <span aria-hidden="true" className="size-2 rounded-full" style={{ background: color }} />
        ) : null}
        {label}
      </span>
      <span className="min-w-0 truncate text-right font-mono tabular-nums text-foreground">
        {value}
      </span>
    </div>
  )
}

/**
 * What a chart with nothing to draw says instead, as SVG text so an export
 * carries it too.
 */
export function ChartEmpty({
  width,
  height,
  title,
  detail,
}: {
  width: number
  height: number
  title: string
  detail?: string
}) {
  return (
    <g>
      <text
        x={width / 2}
        y={height / 2 - (detail ? 8 : 0)}
        textAnchor="middle"
        fontSize={13}
        fontWeight={500}
        fill="var(--muted-foreground)"
      >
        {title}
      </text>
      {detail ? (
        <text
          x={width / 2}
          y={height / 2 + 12}
          textAnchor="middle"
          fontSize={11}
          fill="var(--subtle-foreground)"
        >
          {detail}
        </text>
      ) : null}
    </g>
  )
}
