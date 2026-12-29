"use client";
// How a recipe routes: its kinds of task in its own examples, a strand from each to the model it goes
// to in the chosen style, and what a session's next turns do. Pointing at an example shows its rule.

import { useId, useMemo, useState } from "react";
import { ArrowDown, ArrowRight, ArrowUp, Shuffle } from "lucide-react";
import { Logo } from "@/components/Logo";
import { TITLE } from "@/components/ui";
import { layoutMap, mapModel, stepText } from "@/lib/diagram";
import { modelLogo, modelTitle } from "@/lib/logos";

function Model({ id, pack, size = 18, className = "" }) {
  const logo = modelLogo(id);
  return (
    <span className={`inline-flex min-w-0 items-center gap-2.5 ${className}`}>
      {logo && <Logo id={logo} size={size} />}
      <span className="truncate">{modelTitle(id, pack?.models[id]?.hfId)}</span>
    </span>
  );
}

function Strands({ L, on }) {
  const id = useId();
  const fold = (s) => `color-mix(in oklab, var(--lv-${s.color}) ${Math.round(100 - Math.min(s.rise, 160) / 2.2)}%, var(--lv-fold))`;
  return (
    <svg viewBox={`0 0 ${L.width} ${L.height}`} preserveAspectRatio="none" height={L.height} className="strands w-full overflow-visible" aria-hidden>
      <defs>
        {L.strands.map((s, i) => (
          <linearGradient key={s.name} id={`${id}${i}`} gradientUnits="userSpaceOnUse" x1="0" x2={L.width} y1="0" y2="0">
            <stop offset="0" stopOpacity="0" style={{ stopColor: `var(--lv-${s.color})` }} />
            <stop offset="0.1" style={{ stopColor: `var(--lv-${s.color})` }} />
            <stop offset="0.5" style={{ stopColor: fold(s) }} />
            <stop offset="0.9" style={{ stopColor: `var(--lv-${s.color})` }} />
          </linearGradient>
        ))}
        <linearGradient id={`${id}f`} gradientUnits="userSpaceOnUse" x1="0" x2={L.width} y1="0" y2="0">
          <stop offset="0" stopColor="#fff" stopOpacity="0" /><stop offset="0.12" stopColor="#fff" />
        </linearGradient>
      </defs>
      {L.strands.map((s, i) => (
        <g key={s.name} className="strand" data-off={on && on !== s.name ? "" : undefined} style={{ "--i": i }}>
          <path d={s.body} fill={`url(#${id}${i})`} />
          <path d={s.line} fill="none" stroke={`url(#${id}f)`} strokeWidth="1.2" opacity="0.9" />
          <path d={s.line} pathLength="1000" strokeDasharray="60 2000" className="strand-run" strokeWidth="3" />
        </g>
      ))}
    </svg>
  );
}

const MOVE_ICONS = { up: ArrowUp, keep: ArrowRight, next_model: Shuffle, down: ArrowDown };

export function RecipeMap({ data, pack }) {
  const style = data.packs[pack];
  const levelTitle = (id) => data.levels.find((l) => l.id === id)?.title || id;
  const model = useMemo(() => mapModel(data.recipe, data.setups[pack], data.levels), [data, pack]);
  const L = useMemo(() => layoutMap(model), [model]);
  const [on, setOn] = useState(null);
  const shown = L.rows.find((r) => r.name === on) || L.rows[0];
  const lit = L.rows.find((r) => r.name === on)?.target;
  // One stop for the tab key; the arrow keys go from example to example.
  const onKeyDown = (e) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    const next = step && L.rows[L.rows.findIndex((r) => r.name === shown.name) + step];
    if (!next) return;
    e.preventDefault();
    e.currentTarget.querySelector(`[data-id="${next.name}"]`)?.focus();
  };
  return (
    <>
      <section aria-label={`What ${data.recipe.title} sends where, in its own examples`}>
        {/* Wide: one line an example, its strand, the models. */}
        <div className="relative hidden grid-cols-[minmax(0,1fr)_170px_215px] lg:grid xl:grid-cols-[minmax(0,1fr)_300px_240px]" onMouseLeave={() => setOn(null)}>
          <ol className="relative" style={{ height: L.height }} onKeyDown={onKeyDown}>
            {L.rows.map((r) => (
              <li key={r.name} className="absolute inset-x-0 -translate-y-1/2" style={{ top: r.y }}>
                <button
                  type="button"
                  data-id={r.name}
                  tabIndex={r.name === shown.name ? 0 : -1}
                  onMouseEnter={() => setOn(r.name)}
                  onFocus={() => setOn(r.name)}
                  onBlur={() => setOn(null)}
                  className={`grid h-[46px] w-full grid-cols-[112px_minmax(0,1fr)] pr-2 xl:grid-cols-[132px_minmax(0,1fr)] items-center rounded-lg text-left text-base tracking-[-0.01em] xl:text-[17px] transition-colors ${on && on !== r.name ? "text-muted-foreground" : ""}`}
                >
                  <span className="text-foreground">{r.groupTitle && <span className="font-semibold">{r.groupTitle}</span>}</span>
                  <span className="truncate">{r.example}<span className="sr-only"> Goes to {stepText(r, levelTitle)}. {r.rule}.</span></span>
                </button>
              </li>
            ))}
          </ol>
          <Strands L={L} on={on} />
          <ul className="relative" style={{ height: L.height }}>
            {L.targets.map((t) => (
              <li key={t.id} className={`absolute left-5 right-0 -translate-y-1/2 transition-opacity ${lit && lit !== t.id ? "opacity-40" : ""}`} style={{ top: t.y }}>
                <Model id={t.models[0]} pack={style} className="text-[17px] font-semibold tracking-[-0.01em]" />
                <span className="block pl-7 text-small text-muted-foreground">{t.title}</span>
              </li>
            ))}
          </ul>
        </div>
        <p className="mt-10 hidden min-h-[3.25rem] items-baseline gap-x-6 border-t border-border pt-5 text-[15px] text-muted-foreground lg:flex">
          <code className="shrink-0 font-mono text-[14px] text-foreground">{shown.name}</code>
          <span className="min-w-0 flex-1">{shown.rule}</span>
          <span className="shrink-0">{stepText(shown, levelTitle)}</span>
        </p>

        {/* Narrow: the same, kind by kind. */}
        <ol className="space-y-9 lg:hidden">
          {model.groups.map((g) => (
            <li key={g.id}>
              <p className="text-head font-semibold">{g.title}</p>
              <ul className="mt-3 space-y-4">
                {g.decisions.map((d) => {
                  const t = L.targets.find((x) => x.id === d.target);
                  return (
                    <li key={d.name} className="border-l-4 pl-4" style={{ borderColor: `var(--lv-${t.color})` }}>
                      <span className="block leading-snug">{d.example}</span>
                      <Model id={t.models[0]} pack={style} size={16} className="mt-1.5 text-small font-semibold text-muted-foreground" />
                    </li>
                  );
                })}
              </ul>
            </li>
          ))}
        </ol>
      </section>

      {model.moves.length > 0 && (
        <section aria-labelledby="moves" className="mt-24 lg:mt-32">
          <h2 id="moves" className={TITLE}>As the session goes on.</h2>
          <div className="mt-10 grid gap-x-12 gap-y-10 sm:grid-cols-2 lg:mt-12 lg:grid-cols-4">
            {model.moves.map((m) => {
              const Icon = MOVE_ICONS[m.id];
              return (
                <div key={m.id}>
                  <h3 className="flex items-center gap-2.5 border-b border-border pb-4 text-head font-semibold"><Icon size={20} className="text-accent-text" aria-hidden />{m.title}</h3>
                  <ul className="mt-5 space-y-4 text-muted-foreground">
                    {m.decisions.map((d) => <li key={d.name} title={`${d.name}: ${d.rule}`} className="text-pretty">{d.example}</li>)}
                  </ul>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </>
  );
}

// The same as a table, move by move too: what a keyboard and a screen reader read, and what a reader looks up.
export function DecisionTable({ data, pack }) {
  const style = data.packs[pack];
  const levelTitle = (id) => data.levels.find((l) => l.id === id)?.title || id;
  const { decisions } = mapModel(data.recipe, data.setups[pack], data.levels);
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-[15px]">
        <thead className="text-small text-muted-foreground">
          <tr className="border-b border-border">
            {["Decision", "Rule", "Step", style?.title].map((h) => <th key={h} scope="col" className="py-3 pr-6 text-left font-medium">{h}</th>)}
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {decisions.map((d) => (
            <tr key={d.name} className="align-top">
              <th scope="row" className="whitespace-nowrap py-3 pr-6 text-left font-normal"><code className="font-mono text-[14px]">{d.name}</code></th>
              <td className="min-w-[240px] py-3 pr-6">{d.rule}</td>
              <td className="min-w-[170px] py-3 pr-6">{stepText(d, levelTitle)}</td>
              <td className="min-w-[200px] py-3">
                {d.move ? <span className="text-muted-foreground">the session&apos;s models</span> : <span className="flex flex-col gap-1">{d.models.slice(0, 3).map((id) => <Model key={id} id={id} pack={style} size={15} />)}</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
