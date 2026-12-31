"use client";
// The home page's stage: one session, turn by turn, as a band of light through the models a recipe
// sends it to. Every turn is one of the recipe's own examples; the models are the style's.

import { useId, useRef, useState } from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { Logo } from "@/components/Logo";
import { Segmented } from "@/components/ui";
import { bandBody, bandCenter, bandLine, bandStops } from "@/lib/band";

const LABELS = 232;
const WIDTH = 1240;
const HEIGHT = 330;
const LANES = 258;

const wide = (lanes, turns) => ({
  axis: "x", first: (HEIGHT - LANES) / 2, pitch: LANES / Math.max(lanes - 1, 1), origin: LABELS, column: (WIDTH - LABELS) / turns,
  start: 204, end: 2100, thick: 30, glide: 84, glideMore: 26,
});
const ROW = 120;
const narrow = (lanes, turns) => ({
  axis: "y", first: 12, pitch: 88 / Math.max(lanes - 1, 1), origin: 0, column: ROW,
  start: -8, end: turns * ROW + 24, thick: 15, glide: 58, glideMore: 8,
});

function Band({ lanes, turns, g, className = "", viewBox, fade }) {
  const id = useId();
  const places = turns.map((t) => (g.axis === "y" ? lanes.length - 1 - t.lane : t.lane));
  const colorOf = (place) => (place == null ? "var(--lv-fold)" : `var(--lv-${lanes[g.axis === "y" ? lanes.length - 1 - place : place].id})`);
  const pts = bandCenter(places, g);
  const body = bandBody(pts, g);
  const middle = bandLine(pts, g);
  const run = g.axis === "x" ? { x1: g.start, x2: g.end, y1: 0, y2: 0 } : { x1: 0, x2: 0, y1: g.start, y2: g.end };
  const slip = g.axis === "x" ? "translate(0 16)" : "translate(8 8)";
  return (
    <svg viewBox={viewBox} className={`band-draw overflow-visible ${className}`} aria-hidden>
      <defs>
        <linearGradient id={`${id}c`} gradientUnits="userSpaceOnUse" {...run}>
          {bandStops(places, g).map((s, i) => <stop key={i} offset={s.at} style={{ stopColor: colorOf(s.lane) }} />)}
        </linearGradient>
        <linearGradient id={`${id}f`} gradientUnits="userSpaceOnUse" {...run}>
          {fade.map(([at, on]) => <stop key={at} offset={at} stopColor="#fff" stopOpacity={on} />)}
        </linearGradient>
        <filter id={`${id}s`} x="-10%" y="-60%" width="120%" height="260%"><feGaussianBlur stdDeviation={g.thick * 0.45} /></filter>
        <filter id={`${id}g`} x="-10%" y="-60%" width="120%" height="260%"><feGaussianBlur stdDeviation={g.thick * 0.16} /></filter>
        <mask id={`${id}m`} maskUnits="userSpaceOnUse" x="-100" y="-100" width="2400" height="1200">
          <rect x="-100" y="-100" width="2400" height="1200" fill={`url(#${id}f)`} />
        </mask>
      </defs>
      <g mask={`url(#${id}m)`}>
        <path d={body} transform={slip} fill={`url(#${id}c)`} filter={`url(#${id}s)`} className="band-shade" />
        <path d={body} fill={`url(#${id}c)`} />
        {[-0.31, 0, 0.31].map((o) => (
          <path key={o} d={bandLine(pts, g, o * g.thick)} className="band-line" strokeWidth={g.thick * (o ? 0.066 : 0.046)} opacity={o ? 0.95 : 0.7} />
        ))}
        <path d={middle} pathLength="1000" strokeDasharray="40 2000" className="band-run" strokeWidth={g.thick * 0.42} filter={`url(#${id}g)`} />
        <path d={middle} pathLength="1000" strokeDasharray="28 2000" className="band-run" strokeWidth={g.thick * 0.1} />
      </g>
    </svg>
  );
}

function Lane({ lane, className = "" }) {
  return (
    <span className={`inline-flex items-center gap-2.5 ${className}`}>
      {lane.model?.logo && <Logo id={lane.model.logo} size={18} />}
      <span className="truncate">{lane.model?.title}</span>
    </span>
  );
}

function Wide({ session }) {
  const { lanes, turns } = session;
  const g = wide(lanes.length, turns.length);
  const across = (i) => g.first + i * g.pitch;
  const pct = (n, of) => `${(n / of) * 100}%`;
  const columns = { gridTemplateColumns: `${LABELS}fr repeat(${turns.length}, ${g.column}fr)` };
  const lightAt = (i) => ((g.origin + g.column * (i + 0.1) - g.start) / (g.end - g.start)).toFixed(3);
  const lit = (lane) => turns.findIndex((t) => t.lane === lane);
  return (
    <div className="hidden lg:block">
      <ol className="grid items-end" style={columns}>
        <li aria-hidden />
        {turns.map((t, i) => (
          <li key={t.name} className="turn-on relative self-stretch border-l border-border pb-8 pl-4 pr-4 text-[17px] leading-[1.42] tracking-[-0.01em] text-pretty" style={{ "--at": lightAt(i) }}>
            {t.text}<span className="sr-only"> Goes to {lanes[t.lane].model?.title}, the level {lanes[t.lane].title}.</span>
          </li>
        ))}
      </ol>
      <div className="relative" style={{ aspectRatio: `${WIDTH} / ${HEIGHT}` }} aria-hidden>
        {turns.map((t, i) => (
          <span key={t.name} className="absolute w-px bg-border" style={{ left: pct(g.origin + g.column * i, WIDTH), top: 0, height: pct(across(t.lane), HEIGHT) }} />
        ))}
        {lanes.map((l, i) => (
          <span key={l.id} className="absolute right-0 border-t border-border" style={{ left: pct(LABELS, WIDTH), top: pct(across(i), HEIGHT) }} />
        ))}
        <Band key={turns.map((t) => t.lane).join("")} lanes={lanes} turns={turns} g={g} viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="absolute inset-0 h-full w-full"
          fade={[[0, 0], [0.03, 1], [1, 1]]} />
        {lanes.map((l, i) => (
          <span key={l.id} className="absolute left-0 flex -translate-y-1/2 flex-col" style={{ top: pct(across(i), HEIGHT), width: pct(LABELS - 16, WIDTH) }}>
            <Lane lane={l} className={`text-[14px] font-semibold xl:text-base ${lit(i) >= 0 ? "" : "text-muted-foreground"}`} />
            <span className="pl-7 text-[13px] leading-tight text-muted-foreground">{l.title}</span>
          </span>
        ))}
        {turns.map((t, i) => (
          <code key={t.name} className="absolute -translate-x-1/2 whitespace-nowrap font-mono text-[12.5px] text-muted-foreground" style={{ left: pct(g.origin + g.column * (i + 0.5), WIDTH), top: `calc(${pct(across(t.lane), HEIGHT)} + 24px)` }}>{t.name}</code>
        ))}
      </div>
    </div>
  );
}

function Narrow({ session }) {
  const { lanes, turns } = session;
  const g = narrow(lanes.length, turns.length);
  return (
    <div className="grid grid-cols-[112px_minmax(0,1fr)] gap-5 lg:hidden">
      <Band key={turns.map((t) => t.lane).join("")} lanes={lanes} turns={turns} g={g} viewBox={`0 0 112 ${turns.length * ROW}`} className="band-down w-[112px]"
        fade={[[0, 0], [0.05, 1], [0.93, 1], [1, 0]]} />
      <ol>
        {turns.map((t) => (
          <li key={t.name} className="flex flex-col justify-center gap-1.5" style={{ height: ROW }}>
            <span className="leading-snug">{t.text}</span>
            <Lane lane={lanes[t.lane]} className="text-small font-semibold text-muted-foreground" />
          </li>
        ))}
      </ol>
    </div>
  );
}

export function SessionStage({ recipes, styles }) {
  const [id, setId] = useState(recipes[0].id);
  const [style, setStyle] = useState(styles[0].id);
  const tabs = useRef(null);
  const recipe = recipes.find((r) => r.id === id);
  const session = recipe.sessions[style] || recipe.sessions[recipe.defaultStyle];
  const onKeyDown = (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const next = recipes[(recipes.findIndex((r) => r.id === id) + step + recipes.length) % recipes.length];
    setId(next.id);
    tabs.current?.querySelector(`[data-id="${next.id}"]`)?.focus();
  };
  return (
    <div>
      <div ref={tabs} role="tablist" aria-label="A session on each recipe" onKeyDown={onKeyDown}
        className="-mx-5 flex gap-7 overflow-x-auto border-b border-border px-5 [scrollbar-width:none] sm:mx-0 sm:px-0 [&::-webkit-scrollbar]:hidden">
        {recipes.map((r) => (
          <button
            key={r.id}
            type="button"
            role="tab"
            data-id={r.id}
            id={`tab-${r.id}`}
            aria-selected={r.id === id}
            aria-controls="stage"
            tabIndex={r.id === id ? 0 : -1}
            onClick={() => setId(r.id)}
            className={`-mb-px shrink-0 whitespace-nowrap border-b-2 pb-3.5 text-[15px] transition-colors ${r.id === id ? "border-accent text-foreground" : "border-transparent text-muted-foreground hover:text-foreground"}`}
          >
            {r.title}
          </button>
        ))}
      </div>
      <div id="stage" role="tabpanel" aria-labelledby={`tab-${id}`} className="pt-8">
        <Wide session={session} />
        <Narrow session={session} />
      </div>
      <div className="relative mt-6 flex flex-wrap items-center justify-between gap-x-8 gap-y-5 lg:mt-10">
        <Segmented label="Recommended models" options={styles.map((s) => ({ id: s.id, label: s.title }))} value={style} onChange={setStyle} />
        <Link prefetch={false} href={`/r/${id}/?style=${style}`} className="go">Open {recipe.title} <ArrowRight size={16} aria-hidden /></Link>
      </div>
    </div>
  );
}
