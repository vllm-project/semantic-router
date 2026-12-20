"use client";

import { useEffect, useMemo, useState } from "react";
import { CommandCard, ConfigRow, PillGroup, StatusDot } from "@/components/ui";
import { INSTALL } from "@/lib/router";
import { memoryNote, readiness, requestExamples, serveCommand } from "@/lib/engine";
import { engineSelection, readQuery } from "@/lib/selection";

const QUERY_KEYS = ["judgment", "hardware", "target", "replicas", "lang"];

export function EngineBuilder({ data, initial }) {
  const [sel, setSel] = useState(initial);
  useEffect(() => setSel(engineSelection(data, readQuery(QUERY_KEYS))), [data]);
  const choose = (patch) => {
    const next = { ...sel, ...patch };
    setSel(next);
    const q = new URLSearchParams();
    if (next.judgment) q.set("judgment", next.judgment);
    q.set("hardware", next.hw);
    if (next.target !== "docker") q.set("target", next.target);
    if (next.replicas > 1) q.set("replicas", String(next.replicas));
    if (next.lang !== "curl") q.set("lang", next.lang);
    window.history.replaceState(null, "", `${window.location.pathname}?${q.toString()}`);
  };

  const { dm } = data;
  const hw = data.hardware[sel.hw];
  const platform = hw?.platform || "cpu";
  const platformTitle = data.platforms.find((p) => p.id === platform)?.title || platform;
  const verified = dm.platforms?.[platform] === "verified";
  const judgmentSet = data.judgments[sel.judgment];
  const examples = useMemo(() => requestExamples(dm, judgmentSet), [dm, judgmentSet]);
  const brands = useMemo(() => {
    const groups = new Map();
    for (const h of Object.values(data.hardware)) {
      const key = h.platform === "cpu" ? "CPU" : h.brand;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(h);
    }
    return [...groups];
  }, [data.hardware]);

  const steps = [
    { id: "install", title: "Install vllm-sr", summary: "The CLI runs the decision model in the Router's image; nothing else is installed.", code: INSTALL },
    {
      id: "serve",
      title: `Serve ${dm.title}`,
      summary: sel.target === "kubernetes"
        ? "It deploys the Engine with Helm in the namespace kubectl points at, with no credentials (open weights, a pinned revision)."
        : "It needs no credentials (open weights, a pinned revision) and prints the endpoint and the model ID when it's ready.",
      code: serveCommand(dm, platform, { target: sel.target, replicas: sel.replicas }),
      header: verified ? (
        <span className="text-[12px] font-medium text-verified inline-flex items-center gap-1.5"><StatusDot status="verified" /> Verified on {platformTitle}</span>
      ) : (
        <span className="text-[12px] text-[var(--command-fg)]/65">Unverified on {platformTitle}: its self-check reports unverified</span>
      ),
      note: [memoryNote(dm, hw), sel.target === "docker" ? "Add --dashboard for a playground with the same judgment sets." : null]
        .filter(Boolean).join(" "),
    },
    { id: "ready", title: "Check it's ready", summary: "The Engine lists the models it serves once they're loaded.", code: readiness() },
  ];

  return (
    <div className="space-y-6">
      <section aria-labelledby="choose" className="rounded-xl border border-border divide-y divide-border bg-card">
        <h2 id="choose" className="sr-only">Choose your setup</h2>
        {Object.keys(data.judgments).length > 0 && (
          <ConfigRow id="row-judgment" label="Judgment set" hint={judgmentSet?.summary}>
            <PillGroup
              label="Judgment set"
              value={sel.judgment}
              onChange={(judgment) => choose({ judgment })}
              options={Object.values(data.judgments).map((j) => ({ id: j.id, label: j.title, title: j.summary }))}
              renderOption={(o) => <span className="font-semibold">{o.label}</span>}
            />
          </ConfigRow>
        )}
        <ConfigRow id="row-hw" label="Hardware" hint={<><StatusDot status="verified" className="mr-1 align-middle" /> {dm.title} is verified on that platform.</>}>
          <div className="space-y-1.5">
            {brands.map(([brand, profiles]) => (
              <div key={brand} className="flex flex-wrap items-center gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground w-14 shrink-0">{brand}</span>
                <PillGroup
                  label={`${brand} hardware`}
                  value={sel.hw}
                  onChange={(id) => choose({ hw: id })}
                  options={profiles.map((h) => ({ id: h.id, h, title: h.description || h.displayName }))}
                  renderOption={(o) => (
                    <>
                      <StatusDot status={dm.platforms?.[o.h.platform] === "verified" ? "verified" : null} className="mr-1.5" />
                      <span className="font-semibold">{o.h.displayName}</span>
                      {o.h.perGpuGb > 0 && <span className="text-muted-foreground ml-1.5 font-mono">{o.h.perGpuGb}G/GPU</span>}
                    </>
                  )}
                />
              </div>
            ))}
          </div>
        </ConfigRow>
        <ConfigRow id="row-target" label="Target">
          <PillGroup
            label="Deployment target"
            value={sel.target}
            onChange={(target) => choose({ target })}
            options={[{ id: "docker", label: "Docker" }, { id: "kubernetes", label: "Kubernetes" }]}
            renderOption={(o) => <span className="font-semibold">{o.label}</span>}
          />
        </ConfigRow>
        <ConfigRow id="row-replicas" label="Replicas" hint={platform === "cpu" ? "Independent workers on the host's CPUs." : "One worker per GPU; each needs the model's memory."}>
          <PillGroup
            label="Replicas"
            value={String(sel.replicas)}
            onChange={(n) => choose({ replicas: Number(n) })}
            options={["1", "2", "4", "8"].map((n) => ({ id: n, label: n, disabled: platform !== "cpu" && hw && Number(n) > Math.max(hw.gpuCount, 1) }))}
            renderOption={(o) => <span className="font-mono font-semibold">{o.label}</span>}
          />
        </ConfigRow>
      </section>

      <section aria-labelledby="steps">
        <h2 id="steps" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest mb-3">Run it</h2>
        <ol className="space-y-4">
          {steps.map((step, i) => (
            <StepCard key={step.id} n={i + 1} step={step}>
              <CommandCard code={step.code} header={step.header} note={step.note} />
            </StepCard>
          ))}
          {judgmentSet && (
            <StepCard n={steps.length + 1} step={{ id: "ask", title: `Ask: ${judgmentSet.title}`, summary: "The set's questions in one request; every answer carries the pick and the probability of each option." }}>
              <CommandCard
                code={examples[sel.lang]}
                language={sel.lang === "curl" ? "shell" : sel.lang}
                tabs={[{ id: "curl", label: "curl" }, { id: "python", label: "Python" }, { id: "typescript", label: "TypeScript" }]}
                active={sel.lang}
                onTab={(lang) => choose({ lang })}
                label="Request in"
              />
              {judgmentSet.sample && (
                <details className="mt-3 rounded-lg border border-border">
                  <summary className="cursor-pointer px-3 py-2 text-[13px] font-medium">
                    A recorded answer <span className="text-muted-foreground font-normal">({judgmentSet.sample.model} on {judgmentSet.sample.platform}, {judgmentSet.sample.date})</span>
                  </summary>
                  <pre className="px-3 pb-3 text-[12px] font-mono overflow-x-auto">{JSON.stringify(judgmentSet.sample.response, null, 2)}</pre>
                </details>
              )}
            </StepCard>
          )}
        </ol>
      </section>
    </div>
  );
}

function StepCard({ n, step, children }) {
  return (
    <li className="rounded-xl border border-border bg-card p-4 sm:p-5" aria-labelledby={`step-${step.id}`}>
      <div className="flex items-start gap-3 mb-3">
        <span className="w-6 h-6 rounded-full bg-foreground text-background text-[12px] font-semibold flex items-center justify-center shrink-0 mt-0.5" aria-hidden>{n}</span>
        <div className="min-w-0">
          <h3 id={`step-${step.id}`} className="font-semibold text-[15px] leading-snug"><span className="sr-only">Step {n}: </span>{step.title}</h3>
          {step.summary && <p className="text-[13px] text-muted-foreground mt-0.5 leading-snug">{step.summary}</p>}
        </div>
      </div>
      {children}
    </li>
  );
}
