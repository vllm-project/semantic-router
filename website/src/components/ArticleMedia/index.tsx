import React, { useId, useState } from 'react'
import useBaseUrl from '@docusaurus/useBaseUrl'
import styles from './styles.module.css'

/* Listed first: AV1 takes about half the bytes, and a browser that can't play it moves on to the next source. */
export const AV1_MP4 = 'video/mp4; codecs="av01.0.09M.10"'

type VideoProps = {
  src: string
  /* The same film in AV1. */
  av1?: string
  poster: string
  title: string
  landscape?: boolean
  showcase?: boolean
  children: React.ReactNode
}

export function ArticleVideo({
  src,
  av1,
  poster,
  title,
  landscape = false,
  showcase = false,
  children,
}: VideoProps) {
  const videoUrl = useBaseUrl(src)
  const av1Url = useBaseUrl(av1)
  const posterUrl = useBaseUrl(poster)

  return (
    <figure
      className={showcase ? `${styles.videoFigure} ${styles.showcaseVideoFigure}` : styles.videoFigure}
    >
      <video
        className={landscape ? `${styles.video} ${styles.landscapeVideo}` : styles.video}
        controls
        playsInline
        preload="metadata"
        poster={posterUrl}
        aria-label={title}
        width={landscape ? 1920 : 1080}
        height="1080"
      >
        {av1 && <source src={av1Url} type={AV1_MP4} />}
        <source src={videoUrl} type="video/mp4" />
        <a href={videoUrl}>{title}</a>
      </video>
      <figcaption className={styles.caption}>{children}</figcaption>
    </figure>
  )
}

type FigureProps = {
  src: string
  alt: string
  width: number
  height: number
  diagram?: boolean
  /* The dark-mode image, at the same size as src. */
  darkSrc?: string
  /* The same figure in a taller shape for phones, where a wide one gets too small to read. */
  phone?: { src: string, darkSrc?: string, width: number, height: number }
  children?: React.ReactNode
}

export function ArticleFigure({ src, alt, width, height, diagram = false, darkSrc, phone, children }: FigureProps) {
  const imageUrl = useBaseUrl(src)
  const darkUrl = useBaseUrl(darkSrc ?? src)
  const phoneUrl = useBaseUrl(phone?.src ?? src)
  const phoneDarkUrl = useBaseUrl(phone?.darkSrc ?? phone?.src ?? src)
  const image = (url: string, className: string, phoneImage: string) => {
    const picture = (
      <img
        className={className}
        src={url}
        alt={alt}
        width={width}
        height={height}
        loading="lazy"
        decoding="async"
      />
    )
    return phone
      ? (
          <picture>
            <source media="(max-width: 640px)" srcSet={phoneImage} width={phone.width} height={phone.height} />
            {picture}
          </picture>
        )
      : picture
  }
  const figureClass = [styles.figure, diagram && styles.diagramFigure, darkSrc && styles.themedFigure].filter(Boolean).join(' ')

  return (
    <figure className={figureClass}>
      {/* A frame, not a link: the site's image zoom (docusaurus-plugin-image-zoom) opens the image larger in place. A
        * themed figure keeps both images in the page and the theme hides one, so the zoom binds to each from the first
        * load and a theme switch never swaps an element. */}
      <div className={styles.imageLink}>
        {darkSrc
          ? (
              <>
                {image(imageUrl, `${styles.image} ${styles.lightOnly}`, phoneUrl)}
                {image(darkUrl, `${styles.image} ${styles.darkOnly}`, phoneDarkUrl)}
              </>
            )
          : image(imageUrl, styles.image, phoneUrl)}
      </div>
      {children && <figcaption className={styles.caption}>{children}</figcaption>}
    </figure>
  )
}

type Metric = {
  label: string
  value: string
  before: string
  measure: string
  source: string
  baseline?: string
}

export function ArticleMetrics({ items }: { items: Metric[] }) {
  return (
    <dl className={styles.metrics}>
      {items.map(item => (
        <div className={styles.metric} key={item.label}>
          <dt><a href={item.source}>{item.label}</a></dt>
          <dd>
            <strong>{item.value}</strong>
            <span>{item.measure}</span>
            <small>{`from ${item.before} · ${item.baseline ?? 'previous mmBERT'}`}</small>
          </dd>
        </div>
      ))}
    </dl>
  )
}

type Chart = FigureProps & { label: string }

export function ArticleChartGallery({ charts, label = 'Choose an Omni benchmark' }: { charts: Chart[], label?: string }) {
  const [selected, setSelected] = useState(0)
  const panelId = useId()
  const chart = charts[selected]

  return (
    <div className={styles.chartGallery}>
      <div className={styles.chartChoices} role="group" aria-label={label}>
        {charts.map((item, index) => (
          <button
            type="button"
            key={item.label}
            aria-pressed={selected === index}
            aria-controls={panelId}
            onClick={() => setSelected(index)}
          >
            {item.label}
          </button>
        ))}
      </div>
      <div id={panelId} aria-live="polite">
        <ArticleFigure {...chart} />
      </div>
    </div>
  )
}
