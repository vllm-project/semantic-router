// Exports a chart's SVG as a standalone SVG or PNG file. Theme colours are CSS
// variables on the page, so each element's computed paint and font are written
// inline; overlays marked data-export="skip" (hover marks) are left out.

const STYLE_PROPERTIES = [
  'fill',
  'fill-opacity',
  'stroke',
  'stroke-width',
  'stroke-opacity',
  'stroke-dasharray',
  'stroke-linecap',
  'stroke-linejoin',
  'opacity',
  'font-family',
  'font-size',
  'font-weight',
  'text-anchor',
  'dominant-baseline',
  'visibility',
] as const

const slug = (value: string) =>
  value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48) || 'chart'

export function exportFileName(chart: string, scope: string, extension: 'svg' | 'png'): string {
  return `routing-memory-${slug(chart)}-${slug(scope)}.${extension}`
}

export function serializeSvg(
  svg: SVGSVGElement,
  background: string,
): { text: string; width: number; height: number } {
  const clone = svg.cloneNode(true) as SVGSVGElement
  const sources = [svg, ...Array.from(svg.querySelectorAll('*'))]
  const targets = [clone, ...Array.from(clone.querySelectorAll('*'))]
  sources.forEach((source, index) => {
    const computed = window.getComputedStyle(source)
    const style = STYLE_PROPERTIES.map((property) => [
      property,
      computed.getPropertyValue(property),
    ])
      .filter(([, value]) => value !== '')
      .map(([property, value]) => `${property}:${value}`)
      .join(';')
    const target = targets[index]
    if (style) target.setAttribute('style', style)
    target.removeAttribute('class')
    // The computed values above replace attributes that name a CSS variable.
    for (const attribute of Array.from(target.attributes)) {
      if (attribute.value.includes('var(')) target.removeAttribute(attribute.name)
    }
  })
  clone.querySelectorAll('[data-export="skip"]').forEach((node) => node.remove())
  const box = svg.viewBox?.baseVal
  const width = Math.round(
    box?.width || svg.clientWidth || Number(svg.getAttribute('width')) || 800,
  )
  const height = Math.round(
    box?.height || svg.clientHeight || Number(svg.getAttribute('height')) || 400,
  )
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
  clone.setAttribute('width', String(width))
  clone.setAttribute('height', String(height))
  const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect')
  rect.setAttribute('x', String(box?.x ?? 0))
  rect.setAttribute('y', String(box?.y ?? 0))
  rect.setAttribute('width', String(width))
  rect.setAttribute('height', String(height))
  rect.setAttribute('fill', background)
  clone.insertBefore(rect, clone.firstChild)
  return { text: new XMLSerializer().serializeToString(clone), width, height }
}

export function downloadBlob(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = fileName
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function svgToPng(text: string, width: number, height: number, scale = 2): Promise<Blob> {
  return new Promise((resolve, reject) => {
    const image = new Image()
    const url = URL.createObjectURL(new Blob([text], { type: 'image/svg+xml;charset=utf-8' }))
    image.onload = () => {
      const canvas = document.createElement('canvas')
      canvas.width = width * scale
      canvas.height = height * scale
      const context = canvas.getContext('2d')
      if (!context) {
        URL.revokeObjectURL(url)
        reject(new Error('This browser cannot draw a PNG.'))
        return
      }
      context.scale(scale, scale)
      context.drawImage(image, 0, 0, width, height)
      URL.revokeObjectURL(url)
      canvas.toBlob(
        (blob) => (blob ? resolve(blob) : reject(new Error('The PNG could not be made.'))),
        'image/png',
      )
    }
    image.onerror = () => {
      URL.revokeObjectURL(url)
      reject(new Error('The chart could not be drawn as an image.'))
    }
    image.src = url
  })
}

export async function exportChart(
  svg: SVGSVGElement,
  chart: string,
  scope: string,
  format: 'svg' | 'png',
) {
  const surface = svg.closest('[data-chart-surface]') ?? document.body
  const background = window.getComputedStyle(surface).backgroundColor || '#ffffff'
  const { text, width, height } = serializeSvg(svg, background)
  if (format === 'svg') {
    downloadBlob(
      new Blob([text], { type: 'image/svg+xml;charset=utf-8' }),
      exportFileName(chart, scope, 'svg'),
    )
    return
  }
  downloadBlob(await svgToPng(text, width, height), exportFileName(chart, scope, 'png'))
}
