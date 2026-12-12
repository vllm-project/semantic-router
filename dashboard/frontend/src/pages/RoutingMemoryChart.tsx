import { useState, type ReactNode, type RefObject } from 'react'
import { FileCode2, ImageDown } from 'lucide-react'

import {
  Button,
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  cn,
  toast,
} from '../ui'
import { exportChart } from './routingMemoryExport'

/** A card holding one chart, with PNG and SVG export of the chart's SVG. */
export function ChartFrame({
  title,
  description,
  scope,
  svgRef,
  legend,
  className,
  children,
}: {
  title: string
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
        <CardTitle>{title}</CardTitle>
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
      <CardContent className="flex flex-col gap-2">
        {legend ? (
          <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
            {legend}
          </div>
        ) : null}
        {children}
      </CardContent>
    </Card>
  )
}

export function LegendSwatch({
  color,
  label,
  dashed,
}: {
  color: string
  label: ReactNode
  dashed?: boolean
}) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span
        aria-hidden="true"
        className="inline-block h-2.5 w-3.5 rounded-[3px]"
        style={dashed ? { border: `1.5px dashed ${color}` } : { background: color }}
      />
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
  const left = x > width - 260 ? Math.max(0, x - 252) : x + 12
  return (
    <div
      role="tooltip"
      className="pointer-events-none absolute z-10 min-w-44 max-w-64 rounded-lg border border-border bg-popover/95 px-3 py-2 text-xs shadow-lg backdrop-blur"
      style={{ left, top: Math.max(0, y) }}
    >
      {children}
    </div>
  )
}

export function TipRow({
  label,
  value,
  color,
}: {
  label: ReactNode
  value: ReactNode
  color?: string
}) {
  return (
    <div className="flex items-center justify-between gap-4 py-0.5">
      <span className="inline-flex items-center gap-1.5 text-muted-foreground">
        {color ? (
          <span aria-hidden="true" className="size-2 rounded-full" style={{ background: color }} />
        ) : null}
        {label}
      </span>
      <span className="font-mono tabular-nums text-foreground">{value}</span>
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
