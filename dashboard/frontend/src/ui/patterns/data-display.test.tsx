import { readFileSync } from 'node:fs'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { StatusDot } from './data-display'

describe('StatusDot', () => {
  it('pulses for as long as it shows, or as many times as it is told', () => {
    expect(renderToStaticMarkup(<StatusDot />)).not.toContain('animate-pulse-ring')
    const steady = renderToStaticMarkup(<StatusDot pulse />)
    expect(steady).toContain('animate-pulse-ring')
    expect(steady).not.toContain('animation-iteration-count')
    expect(renderToStaticMarkup(<StatusDot pulse pulseCount={3} />)).toContain(
      'animation-iteration-count:3',
    )
  })

  it('pulses on transform and opacity alone, which the compositor runs without repainting', () => {
    const css = readFileSync(new URL('../styles/theme.css', import.meta.url), 'utf8')
    for (const name of ['pulse-ring', 'pulse-halo']) {
      const frames = css.match(new RegExp(`@keyframes ${name} \\{([\\s\\S]*?)\\n  \\}`))?.[1]
      expect(frames, name).toBeTruthy()
      const properties = [...(frames ?? '').matchAll(/^\s*([a-z-]+):/gm)].map((match) => match[1])
      expect(new Set(properties), name).toEqual(new Set(['transform', 'opacity']))
    }
  })
})
