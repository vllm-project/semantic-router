"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ArrowRight, Search, Sparkles, X } from "lucide-react";
import { Badge, Chip, StateIcon } from "@/components/ui";
import { ProviderMark } from "@/components/Logo";
import { familyTitle } from "@/lib/site";

// Sizes by parameter count, smallest first.
export const SIZES = [
  { id: "under-1b", title: "Under 1B", test: (n) => n < 1e9 },
  { id: "1-5b", title: "1–5B", test: (n) => n >= 1e9 && n < 5e9 },
  { id: "5-10b", title: "5–10B", test: (n) => n >= 5e9 && n < 10e9 },
  { id: "10b-up", title: "10B and up", test: (n) => n >= 10e9 },
];
const KEYS = ["provider", "family", "size", "modality", "platform", "judgment", "q"];
const EMPTY = Object.fromEntries(KEYS.map((k) => [k, ""]));

function readQuery() {
  const sp = new URLSearchParams(window.location.search);
  return Object.fromEntries(KEYS.map((k) => [k, sp.get(k) || ""]));
}

// The smallest model that answers the set and is verified where it will run: a rule a reader
// can check against the cards.
function recommend(models, platform) {
  const verified = models.filter((m) => (platform ? m.platforms[platform] === "verified" : Object.values(m.platforms).includes("verified")));
  return [...verified].sort((a, b) => (a.memoryGib || 0) - (b.memoryGib || 0))[0] || null;
}

const FACETS = {
  provider: (m, v) => m.provider.id === v,
  family: (m, v) => m.family === v,
  size: (m, v) => m.parameterCount != null && SIZES.find((s) => s.id === v)?.test(m.parameterCount),
  modality: (m, v) => m.modalities.includes(v),
  platform: (m, v) => m.platforms[v] === "verified",
  judgment: (m, v) => m.judgments.includes(v),
  q: (m, v) => v.toLowerCase().split(/\s+/).filter(Boolean).every((w) => `${m.id} ${m.description} ${m.family} ${m.provider.name}`.toLowerCase().includes(w)),
};

function FacetRow({ id, label, children }) {
  return (
    <div className="px-4 py-2.5 flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-5">
      <div id={id} className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest sm:w-28 shrink-0">{label}</div>
      <div role="group" aria-labelledby={id} className="flex flex-wrap gap-2">{children}</div>
    </div>
  );
}

export function EngineHub({ catalog }) {
  const [state, setState] = useState(EMPTY);
  useEffect(() => setState(readQuery()), []);
  const update = (patch) => {
    const next = { ...state, ...patch };
    setState(next);
    const sp = new URLSearchParams(Object.entries(next).filter(([, v]) => v));
    window.history.replaceState(null, "", `${window.location.pathname}${sp.toString() ? `?${sp}` : ""}`);
  };
  const toggle = (key, value) => update({ [key]: state[key] === value ? "" : value });
  const matches = (m, except) => KEYS.every((k) => k === except || !state[k] || FACETS[k](m, state[k]));
  const shown = catalog.models.filter((m) => matches(m, null));
  const count = (key, value) => catalog.models.filter((m) => matches(m, key) && FACETS[key](m, value)).length;
  const pick = useMemo(() => (state.judgment ? recommend(shown, state.platform) : null), [shown, state]);
  const defaultHw = { cpu: "cpu", amd: "mi300x", nvidia: "h100" };
  const href = (m) => {
    const sp = new URLSearchParams();
    if (state.judgment) sp.set("judgment", state.judgment);
    if (state.platform && defaultHw[state.platform]) sp.set("hardware", defaultHw[state.platform]);
    return `/e/${m.slug}/${sp.toString() ? `?${sp}` : ""}`;
  };
  const active = KEYS.filter((k) => state[k]).length;
  const judgmentTitle = catalog.judgments.find((j) => j.id === state.judgment)?.title;
  const platformTitle = catalog.platforms.find((p) => p.id === state.platform)?.title;

  return (
    <div className="space-y-10">
      <section aria-labelledby="providers">
        <div className="flex items-baseline gap-2 mb-3">
          <h2 id="providers" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest">Browse by provider</h2>
          <span className="text-[11px] text-muted-foreground">{catalog.providers.length} {catalog.providers.length === 1 ? "provider" : "providers"} · {catalog.models.length} open decision models</span>
        </div>
        <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {catalog.providers.map((p) => {
            const on = state.provider === p.id;
            return (
              <li key={p.id}>
                <button
                  type="button"
                  aria-pressed={on}
                  onClick={() => toggle("provider", p.id)}
                  className={`w-full text-left rounded-2xl border p-4 flex items-center gap-3 transition-all ${on ? "border-vsr-blue ring-1 ring-vsr-blue/30 bg-vsr-blue/5" : "border-border bg-card hover:border-vsr-blue/40"}`}
                >
                  <ProviderMark provider={p} size={32} />
                  <span className="min-w-0 flex-1">
                    <span className="block font-semibold text-[14px] truncate">{p.name}</span>
                    <span className="block text-[12px] text-muted-foreground truncate">{p.families.map(familyTitle).join(" · ")}</span>
                  </span>
                  <span className="text-[13px] font-semibold tabular-nums">{p.models}</span>
                </button>
              </li>
            );
          })}
        </ul>
      </section>

      {catalog.judgments.length > 0 && (
        <section aria-labelledby="judgment-sets">
          <div className="flex items-baseline gap-2 mb-3">
            <h2 id="judgment-sets" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest">Start from a judgment set</h2>
            <span className="text-[11px] text-muted-foreground">ready-made System One questions</span>
          </div>
          <ul className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-3">
            {catalog.judgments.map((j) => {
              const on = state.judgment === j.id;
              return (
                <li key={j.id}>
                  <button
                    type="button"
                    aria-pressed={on}
                    onClick={() => toggle("judgment", j.id)}
                    className={`w-full h-full text-left rounded-2xl border p-4 transition-all flex flex-col gap-2 ${on ? "border-vsr-blue ring-1 ring-vsr-blue/30 bg-vsr-blue/5" : "border-border bg-card hover:border-vsr-blue/40"}`}
                  >
                    <span className="font-semibold text-[14px]">{j.title}</span>
                    <span className="text-[12.5px] text-muted-foreground leading-snug">{j.summary}</span>
                    <span className="mt-auto flex flex-wrap gap-1.5 pt-1">
                      {j.requires.questionTypes.map((t) => <Badge key={t} className="font-mono">{t}</Badge>)}
                      {j.requires.modalities.filter((m) => m !== "text").map((m) => <Badge key={m}>{m}</Badge>)}
                      <Badge className="text-foreground/80">{j.models} models</Badge>
                    </span>
                  </button>
                </li>
              );
            })}
          </ul>
        </section>
      )}

      <section aria-labelledby="models" className="space-y-3">
        <div className="flex items-baseline gap-2">
          <h2 id="models" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest">Decision models</h2>
          <span className="text-[11px] text-muted-foreground" aria-live="polite">{shown.length} of {catalog.models.length}</span>
        </div>
        <div className="rounded-2xl border border-border divide-y divide-border bg-card">
          <div className="px-4 py-3 flex flex-wrap items-center gap-3">
            <label className="relative flex-1 min-w-[220px] max-w-md">
              <span className="sr-only">Search decision models</span>
              <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground" aria-hidden />
              <input
                type="search"
                value={state.q}
                onChange={(e) => update({ q: e.target.value })}
                placeholder="Search decision models"
                className="w-full rounded-lg border border-border bg-background pl-8 pr-3 py-1.5 text-[13px] placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-vsr-blue/40"
              />
            </label>
            {active > 0 && (
              <button type="button" onClick={() => update(EMPTY)} className="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1.5 text-[13px] text-muted-foreground hover:text-foreground hover:bg-muted/40">
                <X size={12} aria-hidden /> Clear filters
              </button>
            )}
          </div>
          {catalog.providers.length > 1 && (
            <FacetRow id="f-provider" label="Provider">
              {catalog.providers.map((p) => <Chip key={p.id} active={state.provider === p.id} count={count("provider", p.id)} onClick={() => toggle("provider", p.id)}>{p.name}</Chip>)}
            </FacetRow>
          )}
          <FacetRow id="f-family" label="Family">
            {catalog.families.map((f) => <Chip key={f} active={state.family === f} count={count("family", f)} onClick={() => toggle("family", f)}>{familyTitle(f)}</Chip>)}
          </FacetRow>
          <FacetRow id="f-size" label="Size">
            {SIZES.map((s) => <Chip key={s.id} active={state.size === s.id} count={count("size", s.id)} onClick={() => toggle("size", s.id)}>{s.title}</Chip>)}
          </FacetRow>
          <FacetRow id="f-modality" label="Reads">
            {catalog.modalities.map((m) => <Chip key={m} active={state.modality === m} count={count("modality", m)} onClick={() => toggle("modality", m)}>{m.charAt(0).toUpperCase() + m.slice(1)}</Chip>)}
          </FacetRow>
          <FacetRow id="f-platform" label="Verified on">
            {catalog.platforms.map((p) => <Chip key={p.id} active={state.platform === p.id} count={count("platform", p.id)} onClick={() => toggle("platform", p.id)}>{p.title}</Chip>)}
          </FacetRow>
        </div>

        {pick && (
          <p className="rounded-xl border border-vsr-blue/30 bg-vsr-blue/5 px-4 py-3 text-[13px] flex flex-wrap items-center gap-2">
            <Sparkles size={14} className="text-accent-text" aria-hidden />
            <span>
              For {judgmentTitle}{platformTitle ? ` on ${platformTitle}` : ""}, start with{" "}
              <Link prefetch={false} href={href(pick)} className="font-mono font-semibold text-accent-text hover:underline">{pick.id}</Link>
              : the smallest model that answers every question in the set and is verified there.
            </span>
          </p>
        )}

        {shown.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-border p-10 text-center text-sm text-muted-foreground">No decision model matches these filters.</div>
        ) : (
          <ul className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
            {shown.map((m) => (
              <li key={m.id}>
                <Link prefetch={false} href={href(m)} className="group h-full rounded-2xl border border-border bg-card hover:border-vsr-blue/50 hover:shadow-lg hover:shadow-vsr-blue/5 transition-all p-4 flex flex-col gap-2.5">
                  <div className="flex items-center gap-2">
                    <ProviderMark provider={m.provider} size={18} />
                    <span className="font-mono text-[13px] font-semibold truncate group-hover:text-accent-text">{m.id}</span>
                    <ArrowRight size={13} className="ml-auto text-muted-foreground/60 group-hover:text-accent-text shrink-0" aria-hidden />
                  </div>
                  <p className="text-[12px] text-muted-foreground leading-snug line-clamp-2">{m.description}</p>
                  <div className="mt-auto flex flex-wrap gap-1.5">
                    {m.parameters && <Badge className="font-mono">{m.parameters}</Badge>}
                    {m.memoryGib && <Badge className="font-mono">{m.memoryGib} GiB</Badge>}
                    <Badge>{familyTitle(m.family)}</Badge>
                    {m.modalities.filter((x) => x !== "text").map((x) => <Badge key={x}>{x}</Badge>)}
                    {m.spans === true && <Badge>spans</Badge>}
                  </div>
                  <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted-foreground border-t border-border pt-2">
                    {catalog.platforms.map((p) => {
                      const verified = m.platforms[p.id] === "verified";
                      return (
                        <span key={p.id} className={`inline-flex items-center gap-1 ${verified ? "text-foreground/85" : ""}`}>
                          <StateIcon state={verified ? "verified" : "unverified"} size={12} />
                          {p.title}<span className="sr-only">{verified ? ": verified" : ": not yet verified"}</span>
                        </span>
                      );
                    })}
                  </div>
                </Link>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
