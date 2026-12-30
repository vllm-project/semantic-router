import React, { useEffect, useId, useRef, useState } from 'react'
import clsx from 'clsx'
import useBaseUrl from '@docusaurus/useBaseUrl'
import CodeBlock from '@theme/CodeBlock'
import { AV1_MP4 } from '@site/src/components/ArticleMedia'
import styles from './styles.module.css'

/* Blocks for the launch layout (front matter `layout: launch`). Each one breaks out to the post's wide container
 * through the `launch-wide` class, reads without JavaScript, and holds still under prefers-reduced-motion. Tab panels
 * stay in the page (stacked in one cell, the inactive ones hidden) so the site's image zoom binds every image and
 * switching never changes the block's height. */
const WIDE = 'launch-wide'

function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(true)
  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)')
    const update = () => setReduced(query.matches)
    update()
    query.addEventListener('change', update)
    return () => query.removeEventListener('change', update)
  }, [])
  return reduced
}

function useTabs(count: number) {
  const [active, setActive] = useState(0)
  const tabs = useRef<(HTMLButtonElement | null)[]>([])
  const select = (index: number, focus = false) => {
    const next = (index + count) % count
    setActive(next)
    if (focus) tabs.current[next]?.focus()
  }
  const onKeyDown = (event: React.KeyboardEvent) => {
    const moves: Record<string, number> = { ArrowRight: active + 1, ArrowLeft: active - 1, Home: 0, End: count - 1 }
    if (!(event.key in moves)) return
    event.preventDefault()
    select(moves[event.key], true)
  }
  return { active, select, tabs, onKeyDown }
}

function pct(p: number): string {
  return `${Math.round(Math.min(Math.max(p, 0), 1) * 100)}%`
}

type HeroProps = {
  poster: string
  av1: string
  webm: string
  mp4: string
  alt: string
  width: number
  height: number
}

/* A muted loop over its poster: the film's first and last frames are the poster, so neither the start nor the loop
 * point shows a jump. Reduced motion keeps the poster alone; the loop plays only while it is on screen. */
export function LaunchHero({ poster, av1, webm, mp4, alt, width, height }: HeroProps) {
  const reduced = useReducedMotion()
  const video = useRef<HTMLVideoElement>(null)
  const [paused, setPaused] = useState(false)
  const posterUrl = useBaseUrl(poster)
  const av1Url = useBaseUrl(av1)
  const webmUrl = useBaseUrl(webm)
  const mp4Url = useBaseUrl(mp4)

  useEffect(() => {
    const element = video.current
    if (reduced || !element) return undefined
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting && !paused) {
        element.play().catch(() => undefined)
      }
      else {
        element.pause()
      }
    }, { threshold: 0.2 })
    observer.observe(element)
    return () => observer.disconnect()
  }, [reduced, paused])

  return (
    <figure className={clsx(styles.hero, WIDE)}>
      <div className={styles.heroFrame} style={{ aspectRatio: `${width} / ${height}` }}>
        <img
          className={styles.heroPoster}
          src={posterUrl}
          alt={alt}
          width={width}
          height={height}
          decoding="async"
          {...{ fetchpriority: 'high' }}
        />
        {!reduced && (
          <video
            ref={video}
            className={styles.heroVideo}
            muted
            loop
            playsInline
            preload="auto"
            poster={posterUrl}
            aria-hidden="true"
            tabIndex={-1}
          >
            <source src={av1Url} type={AV1_MP4} />
            <source src={webmUrl} type="video/webm" />
            <source src={mp4Url} type="video/mp4" />
          </video>
        )}
        {!reduced && (
          <button
            type="button"
            className={styles.heroToggle}
            aria-label={paused ? 'Play the film' : 'Pause the film'}
            onClick={() => setPaused(value => !value)}
          >
            <svg viewBox="0 0 16 16" aria-hidden="true">
              {paused
                ? <path d="M5 3.5v9l7-4.5z" fill="currentColor" />
                : <path d="M5 3.5h2v9H5zM9 3.5h2v9H9z" fill="currentColor" />}
            </svg>
          </button>
        )}
      </div>
    </figure>
  )
}

type Stat = {
  value: string
  label: string
  /* A line under the label, ending on the source's link when there is one. */
  note?: string
  source?: { text: string, href: string }
  /* The band's headline number: it spans the row, larger. */
  headline?: boolean
}
type Bar = { label: string, value: number, display: string }

type NumbersProps = {
  /* What a screen reader calls the block. */
  label?: string
  stats: Stat[]
  chartTitle: string
  bars: Bar[]
  ticks: { value: number, label: string }[]
  note: string
  source?: string
}

/* The highlights' numbers beside a latency chart drawn from the same figures: the bars share one linear scale, from 0
 * to the last tick. */
export function LaunchNumbers({ stats, chartTitle, bars, ticks, note, source, label = 'MOBIUS 1.0 in numbers' }: NumbersProps) {
  const chart = useRef<HTMLDivElement>(null)
  const [armed, setArmed] = useState(false)
  const [shown, setShown] = useState(false)
  const max = ticks[ticks.length - 1].value

  useEffect(() => {
    const element = chart.current
    if (!element || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return undefined
    if (element.getBoundingClientRect().top < window.innerHeight) return undefined
    setArmed(true)
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setShown(true)
        observer.disconnect()
      }
    }, { threshold: 0.4 })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  return (
    <section className={clsx(styles.numbers, WIDE)} aria-label={label}>
      <dl className={styles.stats}>
        {stats.map(stat => (
          <div className={clsx(styles.stat, stat.headline && styles.statHeadline)} key={stat.label}>
            <dt>{stat.label}</dt>
            <dd>{stat.value}</dd>
            {(stat.note || stat.source) && (
              <dd className={styles.statNote}>
                {stat.note}
                {stat.note && stat.source && ' '}
                {stat.source && <a href={stat.source.href}>{stat.source.text}</a>}
              </dd>
            )}
          </div>
        ))}
      </dl>
      <div
        ref={chart}
        className={clsx(styles.chart, armed && styles.chartArmed, shown && styles.chartShown)}
      >
        <p className={styles.chartTitle}>{chartTitle}</p>
        <ul className={styles.chartRows}>
          {bars.map(bar => (
            <li key={bar.label}>
              <span className={styles.chartLabel}>{bar.label}</span>
              <span className={styles.chartTrack} aria-hidden="true">
                <span className={styles.chartBar} style={{ width: pct(bar.value / max) }} />
              </span>
              <span className={styles.chartValue}>{bar.display}</span>
            </li>
          ))}
        </ul>
        <div className={styles.chartAxis} aria-hidden="true">
          <span />
          <span className={styles.chartTicks}>
            {ticks.map(tick => (
              <span key={tick.label} style={{ left: pct(tick.value / max) }}>{tick.label}</span>
            ))}
          </span>
          <span />
        </div>
        <p className={styles.chartNote}>
          {note}
          {source && (
            <>
              {' '}
              <a href={source}>Model card</a>
            </>
          )}
        </p>
      </div>
    </section>
  )
}

type FeatureIcon = 'read' | 'types' | 'inputs' | 'calibrated' | 'extensible' | 'words'

const FEATURE_ICONS: Record<FeatureIcon, React.ReactNode> = {
  read: <path d="M7.5 9a3 3 0 1 0 0 6c2.6 0 6.4-6 9-6a3 3 0 1 1 0 6c-2.6 0-6.4-6-9-6Z" />,
  types: <path d="M4.5 4.5h3v3h-3zM4.5 10.5h3v3h-3zM4.5 16.5h3v3h-3zM10.5 6h9M10.5 12h9M10.5 18h9" />,
  inputs: <path d="M4 7l8-4 8 4-8 4-8-4ZM4 12l8 4 8-4M4 17l8 4 8-4" />,
  calibrated: <path d="M4.5 16a7.5 7.5 0 1 1 15 0M12 16l3.5-4.5M3.5 19.5h17" />,
  extensible: <path d="M4.5 4.5h6v6h-6zM13.5 4.5h6v6h-6zM4.5 13.5h6v6h-6zM16.5 13.5v6M13.5 16.5h6" />,
  words: <path d="M5 5h14v10H10l-4 4v-4H5zM8.5 9h7M8.5 12h4" />,
}

type Feature = { icon: FeatureIcon, title: string, text: string }

export function FeatureGrid({ items }: { items: Feature[] }) {
  return (
    <ul className={clsx(styles.features, WIDE)}>
      {items.map(item => (
        <li className={styles.feature} key={item.title}>
          <svg className={styles.featureIcon} viewBox="0 0 24 24" aria-hidden="true">{FEATURE_ICONS[item.icon]}</svg>
          <strong>{item.title}</strong>
          <span>{item.text}</span>
        </li>
      ))}
    </ul>
  )
}

type Slide = { src: string, alt: string, width: number, height: number, title: string, text: string }

function GallerySlide({ src, alt, width, height, title, text }: Slide) {
  const url = useBaseUrl(src)
  return (
    <figure className={styles.slide}>
      <div className={styles.slideFrame}>
        <img src={url} alt={alt} width={width} height={height} loading="lazy" decoding="async" />
      </div>
      <figcaption>
        <strong>{title}</strong>
        {' '}
        {text}
      </figcaption>
    </figure>
  )
}

/* Whole slides only: the row shows a page of slides that exactly fills the container (three, two on a tablet; one
 * and a peek on a phone), snaps to each slide, and steps a page at a time from the arrows or the dots. */
export function Gallery({ items, label }: { items: Slide[], label: string }) {
  const track = useRef<HTMLDivElement>(null)
  const [paging, setPaging] = useState({ page: 0, pages: 1, pageSize: 1 })

  const measure = () => {
    const element = track.current
    const slide = element?.firstElementChild as HTMLElement | null
    if (!element || !slide) return null
    const gap = parseFloat(getComputedStyle(element).columnGap) || 0
    const pageSize = Math.max(1, Math.floor((element.clientWidth + gap + 1) / (slide.offsetWidth + gap)))
    return { element, pageSize, pageWidth: pageSize * (slide.offsetWidth + gap) }
  }

  useEffect(() => {
    const update = () => {
      const m = measure()
      if (!m) return
      const pages = Math.ceil(items.length / m.pageSize)
      const atEnd = m.element.scrollLeft + m.element.clientWidth >= m.element.scrollWidth - 2
      const page = atEnd ? pages - 1 : Math.min(pages - 1, Math.round(m.element.scrollLeft / m.pageWidth))
      setPaging(current => (current.page === page && current.pages === pages && current.pageSize === m.pageSize
        ? current
        : { page, pages, pageSize: m.pageSize }))
    }
    const element = track.current
    update()
    element?.addEventListener('scroll', update, { passive: true })
    window.addEventListener('resize', update)
    return () => {
      element?.removeEventListener('scroll', update)
      window.removeEventListener('resize', update)
    }
  }, [items.length])

  const go = (page: number) => {
    const m = measure()
    if (!m) return
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    m.element.scrollTo({ left: page * m.pageWidth, behavior: reduced ? 'auto' : 'smooth' })
  }

  const { page, pages, pageSize } = paging

  return (
    <div className={clsx(styles.gallery, WIDE)}>
      <div ref={track} className={styles.galleryTrack} role="region" aria-label={label} tabIndex={0}>
        {items.map(item => <GallerySlide key={item.title} {...item} />)}
      </div>
      <div className={styles.galleryControls}>
        <div className={styles.galleryDots}>
          {Array.from({ length: pages }, (_, index) => {
            const first = index * pageSize + 1
            const last = Math.min(items.length, first + pageSize - 1)
            return (
              <button
                key={index}
                type="button"
                aria-label={first === last ? `Card ${first}` : `Cards ${first} to ${last}`}
                aria-current={page === index ? 'true' : undefined}
                onClick={() => go(index)}
              />
            )
          })}
        </div>
        <div className={styles.galleryArrows}>
          <button type="button" aria-label="Previous" disabled={page === 0} onClick={() => go(page - 1)}>
            <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M10 3.5 5.5 8l4.5 4.5" /></svg>
          </button>
          <button type="button" aria-label="Next" disabled={page >= pages - 1} onClick={() => go(page + 1)}>
            <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M6 3.5 10.5 8 6 12.5" /></svg>
          </button>
        </div>
      </div>
    </div>
  )
}

type Step = { title: string, src: string, alt: string, width: number, height: number, text: string }

function StepFigure({ src, alt, width, height }: Pick<Step, 'src' | 'alt' | 'width' | 'height'>) {
  const url = useBaseUrl(src)
  return <img src={url} alt={alt} width={width} height={height} loading="lazy" decoding="async" />
}

/* How it works, one figure at a time: numbered tabs over a stage that holds every figure, and the text under it. */
export function Stepper({ steps, label }: { steps: Step[], label: string }) {
  const id = useId()
  const { active, select, tabs, onKeyDown } = useTabs(steps.length)

  return (
    <div className={clsx(styles.stepper, WIDE)}>
      <div className={styles.stepTabs} role="tablist" aria-label={label} onKeyDown={onKeyDown}>
        {steps.map((step, index) => (
          <button
            key={step.title}
            ref={(element) => { tabs.current[index] = element }}
            type="button"
            role="tab"
            id={`${id}-tab-${index}`}
            aria-controls={`${id}-panel-${index}`}
            aria-selected={active === index}
            tabIndex={active === index ? 0 : -1}
            className={styles.stepTab}
            onClick={() => select(index)}
          >
            <span className={styles.stepNumber}>{String(index + 1).padStart(2, '0')}</span>
            <span>{step.title}</span>
          </button>
        ))}
      </div>
      <div className={styles.stack}>
        {steps.map((step, index) => (
          <div
            key={step.title}
            role="tabpanel"
            id={`${id}-panel-${index}`}
            aria-labelledby={`${id}-tab-${index}`}
            className={clsx(styles.stackItem, active === index && styles.stackItemActive)}
            aria-hidden={active !== index}
          >
            <div className={styles.stepStage}>
              <StepFigure {...step} />
            </div>
            <div className={styles.stepText}>
              <p>{step.text}</p>
              {index < steps.length - 1 && (
                <button type="button" className={styles.stepNext} tabIndex={active === index ? 0 : -1} onClick={() => select(index + 1)}>
                  {`Next: ${steps[index + 1].title}`}
                  <span aria-hidden="true">→</span>
                </button>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

type Answer = { ask: string, type: string, value: string, p?: number, note?: string }
type Scene = {
  id: string
  label: string
  src: string
  alt: string
  kind: string
  input: { label?: string, text: string }[]
  /* One question whose answers are the rows (a span's labels): each row on one line. */
  question?: string
  answers: Answer[]
}

function SceneAnswers({ scene }: { scene: Scene }) {
  if (scene.question) {
    return (
      <>
        <p className={styles.question}>{scene.question}</p>
        <ol className={clsx(styles.answers, styles.compact)}>
          {scene.answers.map(answer => (
            <li key={answer.ask}>
              <code>{answer.ask}</code>
              <span className={styles.answerValue}><strong>{answer.value}</strong></span>
              {typeof answer.p === 'number' && <span className={styles.answerP}>{answer.p.toFixed(2)}</span>}
            </li>
          ))}
        </ol>
      </>
    )
  }
  return (
    <ol className={styles.answers}>
      {scene.answers.map(answer => (
        <li key={answer.ask}>
          <div className={styles.answerAsk}>
            <span>{answer.ask}</span>
            <code>{answer.type}</code>
          </div>
          <div className={styles.answerValue}>
            <strong>{answer.value}</strong>
            {typeof answer.p === 'number' && <span className={styles.answerP}>{answer.p.toFixed(2)}</span>}
          </div>
          {typeof answer.p === 'number' && (
            <span className={styles.answerBar} aria-hidden="true">
              <span style={{ width: pct(answer.p) }} />
            </span>
          )}
          {answer.note && <span className={styles.answerNote}>{answer.note}</span>}
        </li>
      ))}
    </ol>
  )
}

function SceneImage({ src, alt }: Pick<Scene, 'src' | 'alt'>) {
  const url = useBaseUrl(src)
  return <img src={url} alt={alt} width={1920} height={1080} loading="lazy" decoding="async" />
}

/* See it in action: a tab per capability, each scene beside its input, its questions and the typed answers. */
export function Explorer({ scenes, label, note }: { scenes: Scene[], label: string, note: string }) {
  const id = useId()
  const { active, select, tabs, onKeyDown } = useTabs(scenes.length)

  return (
    <div className={clsx(styles.explorer, WIDE)}>
      <div className={styles.pills} role="tablist" aria-label={label} onKeyDown={onKeyDown}>
        {scenes.map((scene, index) => (
          <button
            key={scene.id}
            ref={(element) => { tabs.current[index] = element }}
            type="button"
            role="tab"
            id={`${id}-tab-${index}`}
            aria-controls={`${id}-panel-${index}`}
            aria-selected={active === index}
            tabIndex={active === index ? 0 : -1}
            className={styles.pill}
            onClick={() => select(index)}
          >
            {scene.label}
          </button>
        ))}
      </div>
      <div className={styles.stack}>
        {scenes.map((scene, index) => (
          <div
            key={scene.id}
            role="tabpanel"
            id={`${id}-panel-${index}`}
            aria-labelledby={`${id}-tab-${index}`}
            className={clsx(styles.stackItem, styles.scene, active === index && styles.stackItemActive)}
            aria-hidden={active !== index}
          >
            <div className={styles.sceneFrame}>
              <SceneImage src={scene.src} alt={scene.alt} />
            </div>
            <div className={styles.answerCard}>
              <div className={styles.answerHead}>
                <span className={styles.kind}>{scene.kind}</span>
                <span className={styles.illustrative}>Illustrative</span>
              </div>
              <div className={styles.input}>
                {scene.input.map(part => (
                  <p key={part.text}>
                    {part.label && <span className={styles.inputLabel}>{part.label}</span>}
                    {part.text}
                  </p>
                ))}
              </div>
              <SceneAnswers scene={scene} />
            </div>
          </div>
        ))}
      </div>
      <p className={styles.explorerNote}>{note}</p>
    </div>
  )
}

type CodeTab = { label: string, language: string, code: string }
type Result = { name: string, value: string, p: number, measure: string }

/* The first call: the request in each language, then the response it returns, read out as one card per answer with
 * the whole JSON a click away. */
export function CodeTabs({ tabs: items, results, response, responseNote }: {
  tabs: CodeTab[]
  results: Result[]
  response: object
  responseNote: string
}) {
  const id = useId()
  const { active, select, tabs, onKeyDown } = useTabs(items.length)

  return (
    <div className={clsx(styles.code, WIDE)}>
      <div className={styles.codeTabs} role="tablist" aria-label="Request" onKeyDown={onKeyDown}>
        {items.map((item, index) => (
          <button
            key={item.label}
            ref={(element) => { tabs.current[index] = element }}
            type="button"
            role="tab"
            id={`${id}-tab-${index}`}
            aria-controls={`${id}-panel-${index}`}
            aria-selected={active === index}
            tabIndex={active === index ? 0 : -1}
            onClick={() => select(index)}
          >
            {item.label}
          </button>
        ))}
      </div>
      {items.map((item, index) => (
        <div
          key={item.label}
          role="tabpanel"
          id={`${id}-panel-${index}`}
          aria-labelledby={`${id}-tab-${index}`}
          hidden={active !== index}
          className={styles.codePanel}
        >
          <CodeBlock language={item.language}>{item.code}</CodeBlock>
        </div>
      ))}
      <div className={styles.codeResponse}>
        <p className={styles.codeResponseHead}>
          <span>Response</span>
          <span>{responseNote}</span>
        </p>
        <ul className={styles.results}>
          {results.map(result => (
            <li key={result.name}>
              <code>{result.name}</code>
              <strong>{result.value}</strong>
              <span className={styles.resultMeasure}>{`${result.measure} ${result.p.toFixed(3)}`}</span>
              <span className={styles.answerBar} aria-hidden="true"><span style={{ width: pct(result.p) }} /></span>
            </li>
          ))}
        </ul>
        <details className={styles.codeJson}>
          <summary>The whole response</summary>
          <div className={styles.codePanel}>
            <CodeBlock language="json">{JSON.stringify(response, null, 2)}</CodeBlock>
          </div>
        </details>
      </div>
    </div>
  )
}

type CardIcon = 'space' | 'weights' | 'serve' | 'card'

const CARD_ICONS: Record<CardIcon, React.ReactNode> = {
  space: <path d="M8 5.5v13l10-6.5z" />,
  weights: <path d="M12 4v11M7.5 10.5 12 15l4.5-4.5M5 19.5h14" />,
  serve: <path d="M4.5 5h15v5h-15zM4.5 14h15v5h-15zM8 7.5h0M8 16.5h0" />,
  card: <path d="M7 3.5h7l4 4v13H7zM14 3.5v4h4M9.5 12h6M9.5 15.5h6" />,
}

type Card = { icon: CardIcon, title: string, text: string, href: string }

/* The closing row: each card is one link, the same height as its neighbours. */
export function LinkCards({ items }: { items: Card[] }) {
  return (
    <ul className={clsx(styles.cards, WIDE)}>
      {items.map(item => (
        <li key={item.href}>
          <a className={styles.card} href={item.href}>
            <svg className={styles.cardIcon} viewBox="0 0 24 24" aria-hidden="true">{CARD_ICONS[item.icon]}</svg>
            <span className={styles.cardBody}>
              <strong>{item.title}</strong>
              <span>{item.text}</span>
            </span>
            <span className={styles.cardArrow} aria-hidden="true">→</span>
          </a>
        </li>
      ))}
    </ul>
  )
}

type MatrixRow = { name: string, logo: string, sub: string, ext: boolean[], open: boolean, us?: boolean }

function MatrixLogo({ src }: { src: string }) {
  return <img className={styles.matrixLogo} src={useBaseUrl(src)} alt="" width={28} height={28} loading="lazy" decoding="async" />
}

const TICK = <path d="M3.5 8.5l3 3 6-6.5" />

function Mark({ on, label }: { on: boolean, label: string }) {
  return on
    ? (
        <span className={styles.matrixYes}>
          <svg viewBox="0 0 16 16" aria-hidden="true">{TICK}</svg>
          <span className={styles.srOnly}>{`${label}: yes`}</span>
        </span>
      )
    : (
        <span className={styles.matrixNo}>
          <span className={styles.srOnly}>{`${label}: no`}</span>
        </span>
      )
}

/* Which question types each model answers as a type of its own, and whether its weights are open: one row a model, the
 * core's three types in one column, then the extensions. */
export function QuestionMatrix({ rows, extensions, note }: { rows: MatrixRow[], extensions: string[], note: string }) {
  return (
    <figure className={clsx(styles.matrix, WIDE)}>
      <div className={styles.matrixScroll} tabIndex={0} role="region" aria-label="Question types compared">
        <table>
          <thead>
            <tr>
              <th scope="col" rowSpan={2}>Model</th>
              <th scope="col" className={styles.matrixGroup}>Core</th>
              <th scope="col" className={styles.matrixGroup} colSpan={extensions.length}>Six extensions</th>
              <th scope="col" className={styles.matrixGroup}>Open</th>
            </tr>
            <tr>
              <th scope="col">Choice, yes/no, score</th>
              {extensions.map(name => <th scope="col" key={name}>{name}</th>)}
              <th scope="col">Weights</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(row => (
              <tr key={row.name} className={clsx(row.us && styles.matrixUs)}>
                <th scope="row">
                  <MatrixLogo src={row.logo} />
                  <span className={styles.matrixName}>
                    <strong>{row.name}</strong>
                    {row.sub && <span>{row.sub}</span>}
                  </span>
                </th>
                <td><Mark on label="Core" /></td>
                {row.ext.map((on, index) => <td key={extensions[index]}><Mark on={on} label={extensions[index]} /></td>)}
                <td><Mark on={row.open} label="Open weights" /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption>{note}</figcaption>
    </figure>
  )
}

/* Trained on AMD: the logo beside the loop every task ran through, drawn as a ring of steps around the MOBIUS mark. */
export function TrainedOnAmd({ loop }: { loop: string[] }) {
  const logo = useBaseUrl('/img/amd-logo.svg')
  const mark = useBaseUrl('/img/blog/mobius-1/logos/mobius.webp')
  const step = 360 / loop.length
  return (
    <section className={clsx(styles.amd, WIDE)} aria-label="Trained and served on AMD Instinct GPUs">
      <div className={styles.amdBrand}>
        <img className={styles.amdLogo} src={logo} alt="AMD" width={160} height={38} decoding="async" />
        <p>
          Trained and served on
          <strong>AMD Instinct™ GPUs</strong>
        </p>
      </div>
      <div className={styles.amdLoop}>
        <svg className={styles.amdRing} viewBox="0 0 100 100" aria-hidden="true">
          <circle cx="50" cy="50" r="40" />
        </svg>
        <img className={styles.amdMark} src={mark} alt="MOBIUS" width={640} height={423} loading="lazy" decoding="async" />
        <ol aria-label="The autoresearch loop">
          {loop.map((name, index) => (
            <li key={name} style={{ '--angle': `${index * step - 90}deg` } as React.CSSProperties}>
              <span>{String(index + 1).padStart(2, '0')}</span>
              {name}
            </li>
          ))}
        </ol>
      </div>
    </section>
  )
}
