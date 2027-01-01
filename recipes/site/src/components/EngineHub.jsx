"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, Search } from "lucide-react";
import { NewMark, Select, TITLE } from "@/components/ui";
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

// The models of taxonomy.yaml's new_models, pinned: a wide card each, in its launch picture (public/covers/).
// The whole card opens the model's page; a format's link opens it on that format.
function NewModels({ models }) {
  if (!models.length) return null;
  return (
    <section aria-labelledby="new-models">
      <h2 id="new-models" className="mb-5 text-head font-semibold">New models</h2>
      <ul className="grid gap-4 xl:grid-cols-2">
        {models.map((m) => (
          <li key={m.id} className={`group relative isolate flex min-h-[330px] flex-col overflow-hidden rounded-2xl bg-[#00011f] p-6 text-white sm:p-7 ${m.cover ? "pt-[218px]" : ""}`}>
            {m.cover && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={m.cover} alt="" className="absolute right-0 top-0 -z-10 h-[230px] w-auto max-w-none mask-b-from-75% transition-transform duration-700 ease-out group-hover:scale-[1.02] motion-reduce:transition-none sm:h-full sm:mask-b-from-100% sm:mask-l-from-70%" />
            )}
            <span className="flex"><NewMark size="lg" onDark /></span>
            <h3 className="mt-3.5 text-[2.125rem] font-semibold leading-tight tracking-[-0.034em]">
              <Link prefetch={false} href={`/e/${m.slug}/`} className="after:absolute after:inset-0 after:rounded-2xl focus-visible:outline-none focus-visible:after:outline-2 focus-visible:after:-outline-offset-4 focus-visible:after:outline-white">{m.title}</Link>
            </h3>
            {m.tagline && <p className="mt-1.5 text-[17px] text-white/80">{m.tagline}</p>}
            <p className="mt-auto pt-6 text-[15px] text-white/80">
              {[m.size || m.parameters, ...m.modalities.map((x) => x.charAt(0).toUpperCase() + x.slice(1))].filter(Boolean).join(" · ")}
            </p>
            <ul aria-label={`${m.title} by format`} className="mt-3 flex flex-wrap gap-2">
              {m.formats.map((f) => (
                <li key={f.id}>
                  <Link
                    prefetch={false}
                    href={`/e/${m.slug}/${formatQuery(m, f.id) ? `?${formatQuery(m, f.id)}` : ""}`}
                    aria-label={`${m.title} in ${f.label}`}
                    className="relative z-10 inline-flex rounded-lg border border-white/30 px-3 py-1.5 font-mono text-[13px] transition-colors hover:border-white hover:bg-white/10 focus-visible:outline-white"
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

const ROW = "grid gap-x-8 lg:grid-cols-[minmax(0,1fr)_84px_112px_150px_170px_20px]";
// What a model is for: its description's first sentence, without its own name in front.
function purpose(m) {
  const first = String(m.description || "").split(/(?<=\w)\. /)[0].replace(/\.$/, "");
  const rest = first.startsWith(`${m.title}, `) ? first.slice(m.title.length + 2) : first;
  return rest.charAt(0).toUpperCase() + rest.slice(1);
}

function Cell({ label, children, className = "" }) {
  return <span className={`text-[15px] leading-[1.7rem] ${className}`}><span className="sr-only">{label}: </span>{children}</span>;
}

// One line a model: its name and what it's for, its size, the memory it needs, what it reads, where it's verified.
function ModelRow({ m, href, platforms }) {
  const verified = platforms.filter((p) => m.platforms[p.id] === "verified").map((p) => (p.id === "amd" ? "AMD" : p.title));
  return (
    <li className="border-b border-border">
      <Link prefetch={false} href={href} className={`${ROW} group relative -mx-5 gap-y-1 rounded-2xl px-5 py-6 transition-colors hover:bg-muted`}>
        <span className="min-w-0">
          <span className="flex items-center gap-2.5 text-[19px] font-semibold leading-[1.7rem] tracking-[-0.015em]">{m.title}{m.isNew && <NewMark />}</span>
          <span className="mt-1 block max-w-[34rem] pr-8 text-[15px] text-muted-foreground lg:pr-0">{purpose(m)}</span>
        </span>
        <span className="contents max-lg:mt-2 max-lg:flex max-lg:flex-wrap max-lg:gap-x-4 max-lg:text-muted-foreground">
          <Cell label="Size" className="font-mono text-[14px]">{m.parameters}</Cell>
          <Cell label="Memory" className="font-mono text-[14px]">{m.memory}</Cell>
          <Cell label="Reads" className="first-letter:uppercase">{m.modalities.join(", ")}</Cell>
          <Cell label="Verified on">{verified.join(", ") || "Not yet"}</Cell>
        </span>
        <ArrowRight size={18} className="absolute right-5 top-7 text-muted-foreground transition-transform group-hover:translate-x-1 group-hover:text-accent-text lg:static lg:mt-1" aria-hidden />
      </Link>
    </li>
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
  const matches = (m, except) => KEYS.every((k) => k === except || !state[k] || FACETS[k](m, state[k]));
  const shown = catalog.models.filter((m) => matches(m, null));
  const count = (key, value) => catalog.models.filter((m) => matches(m, key) && FACETS[key](m, value)).length;
  // A model opens on the format searched for, and on hardware of the chosen platform it's verified on.
  const href = (m) => {
    const sp = new URLSearchParams(formatQuery(m, namedFormat(m.formats, wordsOf(state.q))?.id));
    if (state.platform && m.verifiedOn[state.platform]) sp.set("hardware", m.verifiedOn[state.platform]);
    return `/e/${m.slug}/${sp.toString() ? `?${sp}` : ""}`;
  };
  const active = KEYS.some((k) => state[k]);
  const families = [...new Set(shown.map((m) => m.family))].map((id) => ({ id, title: shown.find((m) => m.family === id).familyTitle, models: shown.filter((m) => m.family === id) }));
  const facet = (key, any, options) => (
    <Select
      label={any}
      value={state[key]}
      active={!!state[key]}
      onChange={(v) => update({ [key]: v })}
      options={[{ id: "", label: any }, ...options.map((o) => ({ id: o.id, label: `${o.title} (${count(key, o.id)})`, disabled: state[key] !== o.id && !count(key, o.id) }))]}
    />
  );

  return (
    <div className="mt-14 space-y-20 lg:mt-20 lg:space-y-28">
      <NewModels models={catalog.models.filter((m) => m.isNew)} />

      <section aria-labelledby="models">
        <h2 id="models" className={TITLE}>{catalog.models.length} open models.</h2>
        <div className="mt-8 grid grid-cols-2 gap-3 md:grid-cols-4 xl:flex">
          <label className="relative col-span-2 min-w-0 md:col-span-4 xl:flex-1">
            <span className="sr-only">Search decision models</span>
            <Search size={16} className="pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2 text-muted-foreground" aria-hidden />
            <input
              type="search"
              value={state.q}
              onChange={(e) => update({ q: e.target.value })}
              placeholder="Search decision models"
              className="h-11 w-full rounded-lg border border-border-strong bg-background pl-10 pr-3 text-base transition-colors placeholder:text-muted-foreground hover:border-foreground/40 sm:text-[15px]"
            />
          </label>
          {catalog.providers.length > 1 && facet("provider", "Any provider", catalog.providers.map((p) => ({ id: p.id, title: p.name })))}
          {facet("family", "Any family", catalog.families)}
          {facet("size", "Any size", SIZES)}
          {facet("modality", "Reads anything", catalog.modalities.map((m) => ({ id: m, title: `Reads ${m}` })))}
          {facet("platform", "Any hardware", catalog.platforms.map((p) => ({ id: p.id, title: `Verified on ${p.title}` })))}
          {active && <button type="button" onClick={() => update(EMPTY)} className="h-11 px-2 text-[15px] text-accent-text hover:underline">Clear</button>}
        </div>
        <p className="sr-only" aria-live="polite">{shown.length} of {catalog.models.length} models</p>

        {shown.length === 0 && <p className="mt-14 text-lead text-muted-foreground">No decision model matches these filters.</p>}
        {families.map((f, i) => (
          <div key={f.id} className={i ? "mt-14" : "mt-10"}>
            <div className={`${ROW} hidden border-b border-border pb-3.5 text-small text-muted-foreground lg:grid`} aria-hidden>
              <span className="text-foreground">{f.title}</span><span>Size</span><span>Memory</span><span>Reads</span><span>Verified on</span><span />
            </div>
            <h3 className="border-b border-border pb-3.5 text-small lg:sr-only">{f.title}</h3>
            <ul>
              {f.models.map((m) => <ModelRow key={m.id} m={m} href={href(m)} platforms={catalog.platforms} />)}
            </ul>
          </div>
        ))}
      </section>
    </div>
  );
}
