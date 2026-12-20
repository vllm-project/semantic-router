"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ArrowRight, Search, X } from "lucide-react";
import { Badge, Chip, StatusDot } from "@/components/ui";
import { recipeIcon } from "@/components/icons";

const FACETS = [
  { key: "scenario", label: "Scenario", values: (r) => [r.scenario] },
  { key: "harness", label: "Harness", values: (r) => r.harnesses.map((h) => h.id) },
  { key: "pack", label: "Models", values: (r) => r.packs.map((p) => p.id) },
];

function readQuery() {
  const sp = new URLSearchParams(window.location.search);
  return {
    scenario: sp.get("scenario") || "",
    harness: sp.get("harness") || "",
    pack: sp.get("pack") || "",
    q: sp.get("q") || "",
  };
}

function writeQuery(state) {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(state)) if (v) sp.set(k, v);
  const qs = sp.toString();
  window.history.replaceState(null, "", `${window.location.pathname}${qs ? `?${qs}` : ""}`);
}

function matchesText(r, q) {
  if (!q) return true;
  const hay = `${r.title} ${r.summary} ${r.scenarioTitle}`.toLowerCase();
  return q.toLowerCase().split(/\s+/).every((w) => hay.includes(w));
}

export function RecipeCatalog({ recipes, facets }) {
  const [state, setState] = useState({ scenario: "", harness: "", pack: "", q: "" });
  useEffect(() => setState(readQuery()), []);
  const update = (patch) => {
    const next = { ...state, ...patch };
    setState(next);
    writeQuery(next);
  };

  const matches = (r, except) => matchesText(r, state.q) && FACETS.every((f) =>
    f.key === except || !state[f.key] || f.values(r).includes(state[f.key]));

  const counts = useMemo(() => Object.fromEntries(FACETS.map((f) => {
    const tally = {};
    for (const r of recipes) {
      if (!matches(r, f.key)) continue;
      for (const v of f.values(r)) tally[v] = (tally[v] || 0) + 1;
    }
    return [f.key, tally];
  })), [recipes, state]); // eslint-disable-line react-hooks/exhaustive-deps

  const shown = recipes.filter((r) => matches(r, null));
  const active = FACETS.filter((f) => state[f.key]).length + (state.q ? 1 : 0);

  return (
    <section aria-labelledby="routing-recipes" className="space-y-3">
      <div className="flex items-baseline gap-2 pb-2 border-b border-border">
        <h2 id="routing-recipes" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest">Routing recipes</h2>
        <span className="text-[11px] text-muted-foreground" aria-live="polite">
          {shown.length}{active ? ` of ${recipes.length}` : ""} {shown.length === 1 ? "recipe" : "recipes"}
        </span>
      </div>

      <div className="rounded-xl border border-foreground/15 divide-y divide-foreground/10 bg-card">
        {FACETS.map((f) => (
          <div key={f.key} className="px-4 py-3 flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-5">
            <div id={`facet-${f.key}`} className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest sm:w-28 shrink-0">{f.label}</div>
            <div role="group" aria-labelledby={`facet-${f.key}`} className="flex flex-wrap gap-2">
              {facets[f.key].map((o) => (
                <Chip
                  key={o.id}
                  active={state[f.key] === o.id}
                  count={counts[f.key][o.id] || 0}
                  onClick={() => update({ [f.key]: state[f.key] === o.id ? "" : o.id })}
                >
                  {o.label}
                </Chip>
              ))}
            </div>
          </div>
        ))}
        <div className="px-4 py-3 flex flex-wrap items-center gap-3">
          <label className="relative flex-1 min-w-[220px] max-w-md">
            <span className="sr-only">Search recipes</span>
            <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" aria-hidden />
            <input
              type="search"
              value={state.q}
              onChange={(e) => update({ q: e.target.value })}
              placeholder="Search recipes"
              className="w-full rounded-lg border border-foreground/20 bg-background pl-8 pr-3 py-1.5 text-[13px] placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-vsr-blue/40"
            />
          </label>
          {active > 0 && (
            <button
              type="button"
              onClick={() => update({ scenario: "", harness: "", pack: "", q: "" })}
              className="inline-flex items-center gap-1 rounded-lg border border-foreground/20 px-2.5 py-1.5 text-[13px] text-muted-foreground hover:text-foreground hover:border-foreground/40 hover:bg-muted/40 transition-colors"
            >
              <X size={12} aria-hidden /> Clear filters
            </button>
          )}
        </div>
      </div>

      {shown.length === 0 ? (
        <div className="rounded-xl border border-dashed border-border p-10 text-center text-sm text-muted-foreground">
          No recipe matches these filters.
        </div>
      ) : (
        <ul className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 pt-1">
          {shown.map((r) => <RecipeCard key={r.id} recipe={r} pack={state.pack} harness={state.harness} />)}
        </ul>
      )}
    </section>
  );
}

// A card opens the recipe on the style and harness the filters picked, in the link's own keys.
function cardHref(r, pack, harness) {
  const q = new URLSearchParams();
  if (pack) q.set("style", pack);
  if (harness) q.set("harness", harness);
  return `/r/${r.id}/${q.toString() ? `?${q}` : ""}`;
}

function RecipeCard({ recipe: r, pack, harness }) {
  const Icon = recipeIcon(r.id);
  return (
    <li>
      <Link prefetch={false}
        href={cardHref(r, pack, harness)}
        className="group h-full rounded-xl border border-border bg-card hover:border-vsr-blue/40 hover:shadow-sm hover:-translate-y-0.5 transition-all p-4 flex flex-col gap-3 min-h-[184px]"
      >
        <div className="flex items-start gap-3">
          <span className="w-9 h-9 rounded-lg bg-vsr-blue/10 text-vsr-blue-strong dark:text-vsr-blue flex items-center justify-center shrink-0" aria-hidden>
            <Icon size={18} />
          </span>
          <div className="min-w-0 flex-1">
            <h3 className="font-semibold text-[15px] leading-tight group-hover:text-vsr-blue-strong dark:group-hover:text-vsr-blue transition-colors">{r.title}</h3>
            <div className="flex items-center gap-1.5 mt-1 text-[11px] text-muted-foreground">
              <span>{r.scenarioTitle}</span>
              {r.version && <><span aria-hidden>·</span><span className="font-mono">v{r.version}</span></>}
              <span aria-hidden>·</span>
              <span>{r.levels} levels, {r.steps} steps</span>
            </div>
          </div>
          <ArrowRight size={14} className="text-muted-foreground/50 group-hover:text-vsr-blue group-hover:translate-x-0.5 transition-all mt-1" aria-hidden />
        </div>
        <p className="text-[13px] text-muted-foreground leading-snug line-clamp-3">{r.summary}</p>
        <div className="mt-auto flex flex-wrap gap-1.5">
          {r.packs.map((p) => <Badge key={p.id} className={p.id === r.defaultPack ? "text-foreground/80" : ""}>{p.title}</Badge>)}
          <Badge><StatusDot status={r.connectVerified ? "verified" : null} />{r.harnesses.length} harnesses</Badge>
        </div>
      </Link>
    </li>
  );
}
