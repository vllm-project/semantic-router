import { dollars, duration, percent } from './workloadMetricFormat'
import type { ArmMetrics } from './workloadAnalysisApi'
import css from './WorkloadWorkspace.module.css'

export default function WorkloadMetricTable({
  left,
  right,
  leftLabel,
  rightLabel,
  total,
}: {
  left: ArmMetrics
  right: ArmMetrics
  leftLabel: string
  rightLabel: string
  total: number
}) {
  const rows = [
    ['Exact match among scored pairs', percent(left.quality_mean), percent(right.quality_mean)],
    ['Cost per request', dollars(left.cost_per_request_usd), dollars(right.cost_per_request_usd)],
    ['Median latency', duration(left.p50_s), duration(right.p50_s)],
    ['p95 latency', duration(left.p95_s), duration(right.p95_s)],
    ['Latency measurements', left.latency_n, right.latency_n],
    ['Completed', `${left.completed}/${total}`, `${right.completed}/${total}`],
  ]
  return (
    <div className={css.metricScroll}>
      <table className={css.metricTable}>
        <thead>
          <tr>
            <th scope="col">Metric</th>
            <th scope="col">{leftLabel}</th>
            <th scope="col">{rightLabel}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, a, b]) => (
            <tr key={name}>
              <th scope="row">{name}</th>
              <td>{a}</td>
              <td>{b}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
