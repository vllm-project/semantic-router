"use client";

import { useMemo, useRef, useState } from "react";
import { Logo } from "@/components/Logo";
import { groupIcon, levelIcon } from "@/components/icons";
import { diagramModel, layoutDiagram, stepText } from "@/lib/diagram";
import { modelLogo, modelTitle } from "@/lib/logos";

// The recipe's architecture: an agent's turns -> its decisions, grouped by role -> the steps and
// models they start on in the chosen style. Hovering (or tapping) a decision shows its rule and
// step; the table under it lists the same for keyboards and screen readers.

function ModelNames({ ids, pack, max = 2 }) {
  const shown = ids.slice(0, max);
  return (
    <span className="flex items-center gap-1.5 min-w-0">
      {shown.map((id) => {
        const logo = modelLogo(id);
        return (
          <span key={id} className="inline-flex items-center gap-1 min-w-0">
            {logo && <Logo id={logo} size={11} className="text-foreground/80" />}
            <span className="truncate">{modelTitle(id, pack?.models[id]?.hfId)}</span>
          </span>
        );
      })}
      {ids.length > max && <span className="text-muted-foreground shrink-0">+{ids.length - max}</span>}
    </span>
  );
}

// On a phone the same flows as a list: each group with a bar as long as its share of the
// example prompts, and the steps its decisions start on.
function CompactFlows({ model, style, levelTitle }) {
  const most = Math.max(...model.groups.map((g) => g.decisions.reduce((n, d) => n + d.w, 0)));
  return (
    <ol className="md:hidden px-4 pt-3 pb-3 space-y-3" aria-hidden="true">
      {model.groups.map((g) => {
        const Icon = groupIcon(g.id);
        const weight = g.decisions.reduce((n, d) => n + d.w, 0);
        const prompts = g.decisions.reduce((n, d) => n + d.prompts, 0);
        const targets = [...new Set(g.decisions.map((d) => d.target))].map((id) => model.targets.find((t) => t.id === id)).filter(Boolean);
        return (
          <li key={g.id} className="grid grid-cols-[64px_1fr] gap-3 items-start">
            <span className="mt-1.5 h-2.5 rounded-full bg-muted overflow-hidden">
              <span className="block h-full rounded-full" style={{ width: `${Math.max((weight / most) * 100, 8)}%`, background: `var(--g-${g.id})` }} />
            </span>
            <span className="min-w-0 text-[12.5px] leading-snug">
              <span className="flex items-center gap-1.5 font-semibold">
                <Icon size={12} style={{ color: `var(--g-${g.id})` }} aria-hidden />{g.title}
                <span className="font-normal text-[11px] text-muted-foreground">
                  {model.weighting === "probes" ? `${prompts} ${prompts === 1 ? "prompt" : "prompts"}` : `${g.decisions.length} decisions`}
                </span>
              </span>
              <span className="block text-muted-foreground text-[12px]">
                → {targets.map((t, i) => (
                  <span key={t.id}>
                    {i > 0 && ", "}
                    {t.kind === "level" ? levelTitle(t.level) : t.title}
                    {t.kind !== "moves" && t.models[0] && i === 0 && <span className="text-foreground/70"> · {modelTitle(t.models[0], style?.models[t.models[0]]?.hfId)}</span>}
                  </span>
                ))}
              </span>
            </span>
          </li>
        );
      })}
    </ol>
  );
}

export function RecipeDiagram({ data, pack }) {
  const style = data.packs[pack];
  const levelTitle = (id) => data.levels.find((l) => l.id === id)?.title || id;
  const model = useMemo(() => diagramModel(data.recipe, data.setups[pack], data.levels), [data, pack]);
  const L = useMemo(() => layoutDiagram(model), [model]);
  const [hover, setHover] = useState(null);
  const box = useRef(null);

  const show = (kind, id, el) => {
    const outer = box.current?.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    if (!outer) return;
    setHover({ kind, id, x: r.right - outer.left + box.current.scrollLeft + 10, y: r.top - outer.top + r.height / 2 });
  };
  const on = (link) => hover && ((hover.kind === "decision" && link.decision === hover.id) || (hover.kind === "target" && link.target === hover.id)
    || (hover.kind === "group" && link.group === hover.id));
  const decisionOn = (d) => hover && ((hover.kind === "decision" && d.name === hover.id) || (hover.kind === "target" && d.target === hover.id) || (hover.kind === "group" && d.group === hover.id));
  const hovered = hover?.kind === "decision" ? L.decisions.find((d) => d.name === hover.id) : null;
  const hoveredTarget = hover?.kind === "target" ? L.targets.find((t) => t.id === hover.id) : null;
  const caption = model.weighting === "probes"
    ? `How ${data.recipe.title} routes its ${model.total} example prompts (probes.yaml)`
    : `${data.recipe.title}'s decisions at equal widths: its structure, not traffic`;

  return (
    <section aria-labelledby="diagram-title" className="rounded-2xl border border-border bg-card">
      <div className="px-4 sm:px-5 pt-4 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 id="diagram-title" className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">How it routes</h2>
        <p className="text-[12px] text-muted-foreground">{caption} · models from {style?.title}</p>
      </div>
      <p className="sr-only">
        A diagram of the recipe&apos;s decisions grouped by role, and the step each starts on. The table after it lists every decision with its rule and step.
      </p>
      <CompactFlows model={model} style={style} levelTitle={levelTitle} />
      <div ref={box} className="relative hidden md:block overflow-x-auto px-3 pb-2" onMouseLeave={() => setHover(null)}>
        <svg viewBox={`0 0 ${L.width} ${L.height}`} className={`sk min-w-[880px] w-full h-auto ${hover ? "sk-dim" : ""}`} aria-hidden="true">
          {L.links.map((l) => (
            <path key={l.id} d={l.d} className={`sk-flow ${on(l) ? "sk-on" : ""}`} style={{ fill: `var(--g-${l.group})` }} />
          ))}
          <rect x={L.left.x} y={L.left.y} width={L.bar} height={L.left.h} rx={2} className="sk-node" />
          <text x={L.left.x - 12} y={L.left.y + L.left.h / 2 - 3} textAnchor="end" className="sk-label" style={{ fontSize: 13 }}>Agent turns</text>
          <text x={L.left.x - 12} y={L.left.y + L.left.h / 2 + 13} textAnchor="end" className="sk-sub" style={{ fontSize: 11.5 }}>
            {model.weighting === "probes" ? `${model.total} example prompts` : `${model.decisions.length} decisions`}
          </text>
          {L.decisions.map((d) => (
            <rect
              key={d.name}
              x={d.x}
              y={d.y}
              width={L.bar}
              height={Math.max(d.h, 2)}
              rx={2}
              className={`sk-seg ${decisionOn(d) ? "sk-on" : ""}`}
              style={{ fill: `var(--g-${d.group})` }}
              onMouseEnter={(e) => show("decision", d.name, e.currentTarget)}
              onClick={(e) => show("decision", d.name, e.currentTarget)}
            />
          ))}
          {L.groups.map((g) => {
            const Icon = groupIcon(g.id);
            const prompts = g.decisions.reduce((n, d) => n + d.prompts, 0);
            return (
              <foreignObject key={g.id} x={L.decisions[0].x + L.bar + 8} y={g.y + g.h / 2 - 17} width={190} height={34}>
                <div
                  className="h-full flex flex-col justify-center text-[12px] leading-tight"
                  onMouseEnter={(e) => show("group", g.id, e.currentTarget)}
                >
                  <span className="inline-flex items-center gap-1.5 font-semibold" style={{ color: `var(--g-${g.id})` }}>
                    <Icon size={12} aria-hidden /> <span className="text-foreground">{g.title}</span>
                  </span>
                  <span className="text-[11px] text-muted-foreground">
                    {g.decisions.length} {g.decisions.length === 1 ? "decision" : "decisions"}{model.weighting === "probes" ? ` · ${prompts} ${prompts === 1 ? "prompt" : "prompts"}` : ""}
                  </span>
                </div>
              </foreignObject>
            );
          })}
          {L.targets.map((t) => (
            <g key={t.id}>
              {t.empty
                ? <rect x={t.x} y={t.y} width={L.bar} height={t.h} rx={2} className="sk-empty" />
                : <rect x={t.x} y={t.y} width={L.bar} height={t.h} rx={2} className="sk-node" onMouseEnter={(e) => show("target", t.id, e.currentTarget)} />}
              <foreignObject x={t.x + L.bar + 8} y={t.y + t.h / 2 - 17} width={L.width - t.x - L.bar - 8} height={34}>
                <div className="h-full flex flex-col justify-center text-[12px] leading-tight" onMouseEnter={(e) => show("target", t.id, e.currentTarget)}>
                  <span className="inline-flex items-center gap-1.5 font-semibold">
                    {t.kind === "level" && (() => { const Icon = levelIcon(t.level); return <Icon size={12} className="text-muted-foreground" aria-hidden />; })()}
                    {t.title}
                    {t.empty && t.kind === "level" && <span className="font-normal text-[11px] text-muted-foreground">reached by session moves</span>}
                  </span>
                  <span className="text-[11px] text-muted-foreground min-w-0">
                    {t.kind === "moves" ? "up, down, same or next model" : <ModelNames ids={t.models} pack={style} max={1} />}
                  </span>
                </div>
              </foreignObject>
            </g>
          ))}
        </svg>
        {(hovered || hoveredTarget) && (
          <div
            role="status"
            className="pointer-events-none absolute z-10 w-[300px] rounded-xl border border-border bg-background/95 backdrop-blur shadow-xl p-3 text-[12px] leading-snug"
            style={{ left: Math.min(hover.x, (box.current?.scrollWidth || 900) - 310), top: Math.max(hover.y - 40, 4) }}
          >
            {hovered && (
              <>
                <div className="flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full" style={{ background: `var(--g-${hovered.group})` }} aria-hidden />
                  <span className="font-mono font-semibold text-[12.5px]">{hovered.name}</span>
                  {model.weighting === "probes" && <span className="ml-auto text-muted-foreground">{hovered.prompts} {hovered.prompts === 1 ? "prompt" : "prompts"}</span>}
                </div>
                <p className="mt-1 text-foreground/90">{hovered.description}</p>
                <dl className="mt-2 grid grid-cols-[44px_1fr] gap-x-2 gap-y-1">
                  <dt className="text-muted-foreground">Rule</dt><dd>{hovered.rule}</dd>
                  <dt className="text-muted-foreground">Step</dt><dd>{stepText(hovered, levelTitle)}</dd>
                  {hovered.models.length > 0 && (<><dt className="text-muted-foreground">Models</dt><dd><ModelNames ids={hovered.models} pack={style} max={3} /></dd></>)}
                </dl>
              </>
            )}
            {hoveredTarget && (
              <>
                <div className="font-semibold">{hoveredTarget.title}</div>
                <p className="mt-1 text-muted-foreground">
                  {hoveredTarget.decisions} {hoveredTarget.decisions === 1 ? "decision starts" : "decisions start"} here
                  {model.weighting === "probes" ? `, ${hoveredTarget.prompts} of ${model.total} example prompts` : ""}.
                </p>
                {hoveredTarget.models.length > 0 && <div className="mt-2"><ModelNames ids={hoveredTarget.models} pack={style} max={4} /></div>}
              </>
            )}
          </div>
        )}
      </div>
      <details className="border-t border-border group">
        <summary className="px-4 sm:px-5 py-2.5 text-[12px] font-medium text-muted-foreground hover:text-foreground select-none">
          Every decision, its rule and its step
        </summary>
        <div className="overflow-x-auto px-4 sm:px-5 pb-4">
          <table className="w-full text-[12px]">
            <thead className="text-[10.5px] uppercase tracking-wider text-muted-foreground">
              <tr className="border-b border-border">
                <th scope="col" className="text-left font-semibold py-2 pr-3">Decision</th>
                <th scope="col" className="text-left font-semibold py-2 pr-3">Rule</th>
                <th scope="col" className="text-left font-semibold py-2 pr-3">Step</th>
                <th scope="col" className="text-left font-semibold py-2 pr-3">{style?.title}</th>
                {model.weighting === "probes" && <th scope="col" className="text-right font-semibold py-2">Prompts</th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {L.groups.flatMap((g) => g.decisions).map((d) => (
                <tr key={d.name} className="align-top">
                  <th scope="row" className="text-left font-normal py-2 pr-3 whitespace-nowrap">
                    <span className="inline-block w-2 h-2 rounded-full mr-1.5 align-middle" style={{ background: `var(--g-${d.group})` }} aria-hidden />
                    <span className="font-mono">{d.name}</span>
                  </th>
                  <td className="py-2 pr-3 min-w-[220px]">{d.rule}</td>
                  <td className="py-2 pr-3 min-w-[140px]">{stepText(d, levelTitle)}</td>
                  <td className="py-2 pr-3">{d.models.length ? <ModelNames ids={d.models} pack={style} max={3} /> : <span className="text-muted-foreground">the session&apos;s models</span>}</td>
                  {model.weighting === "probes" && <td className="py-2 text-right tabular-nums">{d.prompts}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}
