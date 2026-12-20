"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ArrowRight, Search, X } from "lucide-react";
import { Badge, Chip, StatusDot } from "@/components/ui";
import { recipeIcon } from "@/components/icons";

function readQuery() {
  const sp = new URLSearchParams(window.location.search);
  return { group: sp.get("category") || "", q: sp.get("q") || "" };
}

function writeQuery({ group, q }) {
  const sp = new URLSearchParams();
  if (group) sp.set("category", group);
  if (q) sp.set("q", q);
  const qs = sp.toString();
  window.history.replaceState(null, "", `${window.location.pathname}${qs ? `?${qs}` : ""}`);
}

function matchesText(r, q) {
  if (!q) return true;
  const hay = `${r.title} ${r.summary} ${r.groupTitle}`.toLowerCase();
  return q.toLowerCase().split(/\s+/).every((w) => hay.includes(w));
}

export function RecipeCatalog({ recipes, groups, worksWith }) {
  const [state, setState] = useState({ group: "", q: "" });
  useEffect(() => setState(readQuery()), []);
  const update = (patch) => {
    const next = { ...state, ...patch };
    setState(next);
    writeQuery(next);
  };

  const counts = useMemo(() => {
    const tally = {};
    for (const r of recipes) if (matchesText(r, state.q)) tally[r.group] = (tally[r.group] || 0) + 1;
    return tally;
  }, [recipes, state.q]);
  const shown = recipes.filter((r) => matchesText(r, state.q) && (!state.group || r.group === state.group));
  const active = (state.group ? 1 : 0) + (state.q ? 1 : 0);
  const tiers = [
    { label: "One command", items: worksWith.filter((h) => h.oneCommand) },
    { label: "Manual settings", items: worksWith.filter((h) => !h.oneCommand) },
  ].filter((t) => t.items.length);

  return (
    <section aria-labelledby="routing-recipes" className="space-y-3">
      <div className="flex items-baseline gap-2 pb-2 border-b border-border">
        <h2 id="routing-recipes" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest">Routing recipes</h2>
        <span className="text-[11px] text-muted-foreground" aria-live="polite">
          {shown.length}{active ? ` of ${recipes.length}` : ""} {shown.length === 1 ? "recipe" : "recipes"}
        </span>
      </div>

      <div className="rounded-xl border border-foreground/15 divide-y divide-foreground/10 bg-card">
        <div className="px-4 py-3 flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-5">
          <div id="facet-category" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest sm:w-28 shrink-0">Category</div>
          <div role="group" aria-labelledby="facet-category" className="flex flex-wrap gap-2">
            {groups.map((g) => (
              <Chip key={g.id} active={state.group === g.id} count={counts[g.id] || 0} onClick={() => update({ group: state.group === g.id ? "" : g.id })}>
                {g.label}
              </Chip>
            ))}
          </div>
        </div>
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
              onClick={() => update({ group: "", q: "" })}
              className="inline-flex items-center gap-1 rounded-lg border border-foreground/20 px-2.5 py-1.5 text-[13px] text-muted-foreground hover:text-foreground hover:border-foreground/40 hover:bg-muted/40 transition-colors"
            >
              <X size={12} aria-hidden /> Clear filters
            </button>
          )}
        </div>
        <div className="px-4 py-3 flex flex-col sm:flex-row sm:items-start gap-2 sm:gap-5">
          <div className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest sm:w-28 sm:pt-0.5 shrink-0">Works with</div>
          <div className="flex flex-wrap items-baseline gap-x-6 gap-y-1.5">
            <dl className="flex flex-wrap items-baseline gap-x-6 gap-y-1.5 text-[13px]">
              {tiers.map((t) => (
                <div key={t.label} className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
                  <dt className="text-[11px] text-muted-foreground">{t.label}</dt>
                  <dd className="flex flex-wrap gap-1.5">
                    {t.items.map((h) => (
                      <Link
                        key={h.id}
                        prefetch={false}
                        href={`/harnesses/${h.id}/`}
                        className="inline-flex items-center gap-1 rounded-md border border-border px-1.5 py-0.5 text-[12px] text-foreground/80 hover:border-vsr-blue/60 hover:text-foreground transition-colors"
                      >
                        {h.title}
                        {h.level === "preview" && <span className="text-[11px] text-amber-700 dark:text-amber-400">Preview</span>}
                      </Link>
                    ))}
                  </dd>
                </div>
              ))}
            </dl>
            <Link prefetch={false} href="/harnesses/" className="text-[12px] text-vsr-blue-strong dark:text-vsr-blue underline">Support matrix</Link>
          </div>
        </div>
      </div>

      {shown.length === 0 ? (
        <div className="rounded-xl border border-dashed border-border p-10 text-center text-sm text-muted-foreground">
          No recipe matches these filters.
        </div>
      ) : (
        <ul className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 pt-1">
          {shown.map((r) => <RecipeCard key={r.id} recipe={r} />)}
        </ul>
      )}
    </section>
  );
}

function RecipeCard({ recipe: r }) {
  const Icon = recipeIcon(r.id);
  return (
    <li>
      <Link
        prefetch={false}
        href={`/r/${r.id}/`}
        className="group h-full rounded-xl border border-border bg-card hover:border-vsr-blue/40 hover:shadow-sm hover:-translate-y-0.5 transition-all p-4 flex flex-col gap-3 min-h-[176px]"
      >
        <div className="flex items-start gap-3">
          <span className="w-9 h-9 rounded-lg bg-vsr-blue/10 text-vsr-blue-strong dark:text-vsr-blue flex items-center justify-center shrink-0" aria-hidden>
            <Icon size={18} />
          </span>
          <div className="min-w-0 flex-1">
            <h3 className="font-semibold text-[15px] leading-tight group-hover:text-vsr-blue-strong dark:group-hover:text-vsr-blue transition-colors">{r.title}</h3>
            <div className="flex items-center gap-1.5 mt-1 text-[11px] text-muted-foreground">
              <span>{r.groupTitle}</span>
              {r.version && <><span aria-hidden>·</span><span className="font-mono">v{r.version}</span></>}
              <span aria-hidden>·</span>
              <span>{r.levels} levels, {r.steps} steps</span>
            </div>
          </div>
          <ArrowRight size={14} className="text-muted-foreground/50 group-hover:text-vsr-blue group-hover:translate-x-0.5 transition-all mt-1" aria-hidden />
        </div>
        <p className="text-[13px] text-muted-foreground leading-snug line-clamp-3">{r.summary}</p>
        <div className="mt-auto flex flex-wrap gap-1.5">
          <Badge className="text-foreground/80">{r.defaultPack} by default</Badge>
          {r.connectVerified && <Badge><StatusDot status="verified" />connect checks pass</Badge>}
        </div>
      </Link>
    </li>
  );
}
