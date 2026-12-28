"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, Search, X } from "lucide-react";
import { Badge, Chip, NewMark, StateIcon } from "@/components/ui";
import { ProviderMark } from "@/components/Logo";
import { formatQuery, namedFormat } from "@/lib/formats";

// Sizes by parameter count, smallest first.
export const SIZES = [
  { id: "under-1b", title: "Under 1B", test: (n) => n < 1e9 },
  { id: "1-5b", title: "1–5B", test: (n) => n >= 1e9 && n < 5e9 },
  { id: "5-10b", title: "5–10B", test: (n) => n >= 5e9 && n < 10e9 },
  { id: "10b-up", title: "10B and up", test: (n) => n >= 10e9 },
];
const KEYS = ["provider", "family", "size", "modality", "platform", "q"];
const EMPTY = Object.fromEntries(KEYS.map((k) => [k, ""]));

function readQuery() {
  const sp = new URLSearchParams(window.location.search);
  return Object.fromEntries(KEYS.map((k) => [k, sp.get(k) || ""]));
}

const wordsOf = (q) => q.toLowerCase().split(/\s+/).filter(Boolean);

const FACETS = {
  provider: (m, v) => m.provider.id === v,
  family: (m, v) => m.family === v,
  size: (m, v) => m.parameterCount != null && SIZES.find((s) => s.id === v)?.test(m.parameterCount),
  modality: (m, v) => m.modalities.includes(v),
  platform: (m, v) => m.platforms[v] === "verified",
  q: (m, v) => wordsOf(v).every((w) => `${m.title} ${m.description} ${m.family} ${m.provider.name} ${m.formats.map((f) => `${f.modelId} ${f.id}`).join(" ")}`.toLowerCase().includes(w)),
};

function FacetRow({ id, label, children }) {
  return (
    <div className="px-4 py-2.5 flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-5">
      <div id={id} className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest sm:w-28 shrink-0">{label}</div>
      <div role="group" aria-labelledby={id} className="flex flex-wrap gap-2">{children}</div>
    </div>
  );
}

// The models of taxonomy.yaml's new_models, pinned: a wide card each, in its launch picture (public/covers/).
// The whole card opens the model's page; a format's link opens it on that format.
function NewModels({ models }) {
  if (!models.length) return null;
  return (
    <section aria-labelledby="new-models">
      <h2 id="new-models" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest mb-3">New models</h2>
      <ul className="grid gap-4 xl:grid-cols-2">
        {models.map((m) => (
          <li key={m.id} className={`group relative isolate flex min-h-[320px] flex-col overflow-hidden rounded-2xl bg-[#00011f] p-6 text-white sm:p-7 ${m.cover ? "pt-[218px]" : ""}`}>
            {m.cover && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={m.cover} alt="" className="absolute right-0 top-0 -z-10 h-[230px] w-auto max-w-none mask-b-from-75% transition-transform duration-700 ease-out group-hover:scale-[1.02] motion-reduce:transition-none sm:h-full sm:mask-b-from-100% sm:mask-l-from-70%" />
            )}
            <span className="flex"><NewMark size="lg" onDark /></span>
            <h3 className="mt-3 text-[30px] font-semibold leading-tight tracking-tight">
              <Link prefetch={false} href={`/e/${m.slug}/`} className="after:absolute after:inset-0 after:rounded-2xl focus-visible:outline-none focus-visible:after:outline-2 focus-visible:after:-outline-offset-4 focus-visible:after:outline-white">{m.title}</Link>
            </h3>
            {m.tagline && <p className="mt-2 text-[16px] text-white/80">{m.tagline}</p>}
            <p className="mt-auto pt-6 text-[14px] text-white/80">
              {[m.size || m.parameters, ...m.modalities.map((x) => x.charAt(0).toUpperCase() + x.slice(1))].filter(Boolean).join(" · ")}
            </p>
            <ul aria-label={`${m.title} by format`} className="mt-3 flex flex-wrap gap-2">
              {m.formats.map((f) => (
                <li key={f.id}>
                  <Link
                    prefetch={false}
                    href={`/e/${m.slug}/${formatQuery(m, f.id) ? `?${formatQuery(m, f.id)}` : ""}`}
                    aria-label={`${m.title} in ${f.label}`}
                    className="relative z-10 inline-flex rounded-lg border border-white/30 px-3 py-1.5 font-mono text-[13px] font-medium transition-colors hover:border-white hover:bg-white/10 focus-visible:outline-white"
                  >
                    {f.label}
                  </Link>
                </li>
              ))}
            </ul>
          </li>
        ))}
      </ul>
    </section>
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
  // A model opens on the format searched for, and on hardware of the chosen platform it's verified on.
  const href = (m) => {
    const sp = new URLSearchParams(formatQuery(m, namedFormat(m.formats, wordsOf(state.q))?.id));
    if (state.platform && m.verifiedOn[state.platform]) sp.set("hardware", m.verifiedOn[state.platform]);
    return `/e/${m.slug}/${sp.toString() ? `?${sp}` : ""}`;
  };
  const active = KEYS.filter((k) => state[k]).length;

  return (
    <div className="space-y-10">
      <NewModels models={catalog.models.filter((m) => m.isNew)} />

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
                    <span className="block text-[12px] text-muted-foreground truncate">{p.families.map((f) => f.title).join(" · ")}</span>
                  </span>
                  <span className="text-[13px] font-semibold tabular-nums">{p.models}</span>
                </button>
              </li>
            );
          })}
        </ul>
      </section>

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
            {catalog.families.map((f) => <Chip key={f.id} active={state.family === f.id} count={count("family", f.id)} onClick={() => toggle("family", f.id)}>{f.title}</Chip>)}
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
                    {m.isNew && <NewMark />}
                    <ArrowRight size={13} className="ml-auto text-muted-foreground/60 group-hover:text-accent-text shrink-0" aria-hidden />
                  </div>
                  <p className="text-[12px] text-muted-foreground leading-snug line-clamp-2">{m.description}</p>
                  <div className="mt-auto flex flex-wrap gap-1.5">
                    {m.parameters && <Badge className="font-mono">{m.parameters}</Badge>}
                    {m.memory && <Badge className="font-mono">{m.memory}</Badge>}
                    {m.formats.map((f) => <Badge key={f.id} className="font-mono">{f.label}</Badge>)}
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    <Badge>{m.familyTitle}</Badge>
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
