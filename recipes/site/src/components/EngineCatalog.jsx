"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ArrowRight, Sparkles, X } from "lucide-react";
import { Badge, Chip, StatusDot } from "@/components/ui";
import { familyTitle } from "@/lib/site";

function readQuery() {
  const sp = new URLSearchParams(window.location.search);
  return { judgment: sp.get("judgment") || "", platform: sp.get("platform") || "", family: sp.get("family") || "" };
}

// The smallest model that answers the set and is verified where it will run: a rule a reader
// can check against the cards.
function recommend(models, platform) {
  const verified = models.filter((m) => (platform ? m.platforms[platform] === "verified" : Object.values(m.platforms).includes("verified")));
  return [...verified].sort((a, b) => (a.memoryGib || 0) - (b.memoryGib || 0))[0] || null;
}

export function EngineCatalog({ catalog }) {
  const [state, setState] = useState({ judgment: "", platform: "", family: "" });
  useEffect(() => setState(readQuery()), []);
  const update = (patch) => {
    const next = { ...state, ...patch };
    setState(next);
    const sp = new URLSearchParams(Object.entries(next).filter(([, v]) => v));
    window.history.replaceState(null, "", `${window.location.pathname}${sp.toString() ? `?${sp}` : ""}`);
  };
  const matches = (m, except) =>
    (except === "judgment" || !state.judgment || m.judgments.includes(state.judgment))
    && (except === "platform" || !state.platform || m.platforms[state.platform] === "verified")
    && (except === "family" || !state.family || m.family === state.family);
  const shown = catalog.models.filter((m) => matches(m, null));
  const count = (key, value) => catalog.models.filter((m) => matches(m, key) && (
    key === "judgment" ? m.judgments.includes(value) : key === "platform" ? m.platforms[value] === "verified" : m.family === value)).length;
  const pick = useMemo(() => (state.judgment ? recommend(shown, state.platform) : null), [shown, state]);
  const defaultHw = { cpu: "cpu", amd: "mi300x", nvidia: "h100" };
  const href = (m) => {
    const sp = new URLSearchParams();
    if (state.judgment) sp.set("judgment", state.judgment);
    if (state.platform && defaultHw[state.platform]) sp.set("hardware", defaultHw[state.platform]);
    return `/e/${m.slug}/${sp.toString() ? `?${sp}` : ""}`;
  };
  const active = Object.values(state).filter(Boolean).length;
  const judgmentTitle = catalog.judgments.find((j) => j.id === state.judgment)?.title;
  const platformTitle = catalog.platforms.find((p) => p.id === state.platform)?.title;

  return (
    <div className="space-y-8">
      {catalog.judgments.length > 0 && (
      <section aria-labelledby="judgment-sets" className="space-y-3">
        <div className="flex items-baseline gap-2 pb-2 border-b border-border">
          <h2 id="judgment-sets" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest">Start from a judgment set</h2>
          <span className="text-[11px] text-muted-foreground">ready-made System One questions</span>
        </div>
        <ul className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
          {catalog.judgments.map((j) => {
            const on = state.judgment === j.id;
            return (
              <li key={j.id}>
                <button
                  type="button"
                  aria-pressed={on}
                  onClick={() => update({ judgment: on ? "" : j.id })}
                  className={`w-full h-full text-left rounded-xl border p-4 transition-all flex flex-col gap-2 ${on ? "border-vsr-blue ring-1 ring-vsr-blue/30 bg-vsr-blue/5" : "border-border bg-card hover:border-vsr-blue/40 hover:shadow-sm"}`}
                >
                  <span className="font-semibold text-[15px]">{j.title}</span>
                  <span className="text-[13px] text-muted-foreground leading-snug">{j.summary}</span>
                  <span className="mt-auto flex flex-wrap gap-1.5">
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
        <div className="flex items-baseline gap-2 pb-2 border-b border-border">
          <h2 id="models" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest">{catalog.judgments.length > 0 ? "Or pick a model" : "Pick a model"}</h2>
          <span className="text-[11px] text-muted-foreground" aria-live="polite">{shown.length} of {catalog.models.length} decision models</span>
        </div>
        <div className="rounded-xl border border-foreground/15 divide-y divide-foreground/10 bg-card">
          <div className="px-4 py-3 flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-5">
            <div id="f-platform" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest sm:w-28 shrink-0">Verified on</div>
            <div role="group" aria-labelledby="f-platform" className="flex flex-wrap gap-2">
              {catalog.platforms.map((p) => (
                <Chip key={p.id} active={state.platform === p.id} count={count("platform", p.id)} onClick={() => update({ platform: state.platform === p.id ? "" : p.id })}>{p.title}</Chip>
              ))}
            </div>
          </div>
          <div className="px-4 py-3 flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-5">
            <div id="f-family" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest sm:w-28 shrink-0">Family</div>
            <div role="group" aria-labelledby="f-family" className="flex flex-wrap gap-2">
              {catalog.families.map((f) => (
                <Chip key={f} active={state.family === f} count={count("family", f)} onClick={() => update({ family: state.family === f ? "" : f })}>{familyTitle(f)}</Chip>
              ))}
              {active > 0 && (
                <button type="button" onClick={() => update({ judgment: "", platform: "", family: "" })} className="inline-flex items-center gap-1 rounded-lg border border-foreground/20 px-2.5 py-1.5 text-[13px] text-muted-foreground hover:text-foreground hover:bg-muted/40">
                  <X size={12} aria-hidden /> Clear
                </button>
              )}
            </div>
          </div>
        </div>

        {pick && (
          <p className="rounded-xl border border-vsr-blue/30 bg-vsr-blue/5 px-4 py-3 text-[13px] flex flex-wrap items-center gap-2">
            <Sparkles size={14} className="text-vsr-blue-strong dark:text-vsr-blue" aria-hidden />
            <span>
              For {judgmentTitle}{platformTitle ? ` on ${platformTitle}` : ""}, start with{" "}
              <Link prefetch={false} href={href(pick)} className="font-mono font-semibold text-vsr-blue-strong dark:text-vsr-blue hover:underline">{pick.id}</Link>
              : the smallest model that answers every question in the set and is verified there.
            </span>
          </p>
        )}

        <ul className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
          {shown.map((m) => (
            <li key={m.id}>
              <Link prefetch={false} href={href(m)} className="group h-full rounded-xl border border-border bg-card hover:border-vsr-blue/40 hover:shadow-sm hover:-translate-y-0.5 transition-all p-3.5 flex flex-col gap-2">
                <div className="flex items-center gap-2">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src="/brand/vllm-sr-mark.svg" alt="" width={20} height={20} className="shrink-0" />
                  <span className="font-mono text-[13px] font-semibold truncate group-hover:text-vsr-blue-strong dark:group-hover:text-vsr-blue">{m.id}</span>
                  <ArrowRight size={13} className="ml-auto text-muted-foreground/50 group-hover:text-vsr-blue shrink-0" aria-hidden />
                </div>
                <p className="text-[12px] text-muted-foreground leading-snug line-clamp-2">{m.description}</p>
                <div className="mt-auto flex flex-wrap gap-1.5">
                  {m.parameters && <Badge className="font-mono">{m.parameters}</Badge>}
                  {m.memoryGib && <Badge className="font-mono">{m.memoryGib} GiB</Badge>}
                  {m.modalities.filter((x) => x !== "text").map((x) => <Badge key={x}>{x}</Badge>)}
                  {m.spans === true && <Badge>spans</Badge>}
                </div>
                <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-muted-foreground">
                  {catalog.platforms.map((p) => (
                    <span key={p.id} className="inline-flex items-center gap-1">
                      {m.platforms[p.id] === "verified" ? <StatusDot status="verified" /> : <span className="inline-block w-1.5 h-1.5 rounded-full border border-muted-foreground/50" aria-hidden />}
                      {p.title}<span className="sr-only">{m.platforms[p.id] === "verified" ? " verified" : " unverified"}</span>
                    </span>
                  ))}
                </div>
              </Link>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
