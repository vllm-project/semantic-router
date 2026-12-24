export const percent = (value: number | null) =>
  value == null ? 'Unavailable' : `${(value * 100).toFixed(1)}%`
export const points = (value: number | null) =>
  value == null ? 'Unavailable' : `${value > 0 ? '+' : ''}${(value * 100).toFixed(1)} pp`
export const dollars = (value: number | null) =>
  value == null ? 'Unknown' : '$' + value.toLocaleString(undefined, { maximumFractionDigits: 8 })
export const duration = (value: number | null) =>
  value == null ? 'Unavailable' : `${Math.round(value * 1000)} ms`
