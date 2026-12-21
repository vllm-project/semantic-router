"use client";

import { useEffect, useMemo, useState } from "react";
import { CommandCard, ConfigRow, PillGroup, StatusBadge } from "@/components/ui";
import { HardwarePicker, evidence } from "@/components/HardwarePicker";
import { INSTALL } from "@/lib/router";
import { hardwareState } from "@/lib/hardware";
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
  const state = hardwareState(dm, hw, data.hardware);
  const judgmentSet = data.judgments[sel.judgment];
  const examples = useMemo(() => requestExamples(dm, judgmentSet), [dm, judgmentSet]);
  const where = hw ? (platform === "cpu" ? "CPU" : `${hw.brand} ${hw.displayName}`) : "this hardware";
  const badge = state.state === "verified"
    ? <StatusBadge state="verified" href={evidence(dm, state)?.href}>Verified on {where}</StatusBadge>
    : <StatusBadge state={state.state}>{state.state === "unsupported" ? "Not supported" : "Not yet verified"} on {where}{state.reason ? `: ${state.reason}` : ""}</StatusBadge>;

  const steps = [
    { id: "install", title: "Install vllm-sr", summary: "The CLI runs the decision model in the Router's image; nothing else is installed.", code: INSTALL },
    {
      id: "serve",
      title: `Serve ${dm.title}`,
      summary: sel.target === "kubernetes"
        ? "It deploys the Engine with Helm in the namespace kubectl points at, with no credentials (open weights, a pinned revision)."
        : "It needs no credentials (open weights, a pinned revision) and prints the endpoint and the model ID when it's ready.",
      code: serveCommand(dm, platform, { target: sel.target, replicas: sel.replicas }),
      badge,
      views: [{ id: "curl", label: "cURL", code: `${readiness()}\n\n${examples.curl}`, note: "The readiness check, then the judgment set's request." }],
      note: [memoryNote(dm, hw), sel.target === "docker" ? "Add --dashboard for a playground with the same judgment sets." : null].filter(Boolean).join(" "),
    },
    { id: "ready", title: "Check it's ready", summary: "The Engine lists the models it serves once they're loaded.", code: readiness() },
  ];

  return (
    <div className="space-y-6">
      <section aria-labelledby="choose" className="rounded-2xl border border-border divide-y divide-border bg-card">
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
        <ConfigRow id="row-hw" label="Hardware">
          <HardwarePicker hardware={data.hardware} dm={dm} value={sel.hw} onChange={(id) => choose({ hw: id })} lockUnsupported />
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
              <CommandCard code={step.code} badge={step.badge} note={step.note} views={step.views} />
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
                <details className="mt-3 rounded-xl border border-border">
                  <summary className="px-3 py-2 text-[13px] font-medium">
                    A recorded answer <span className="text-muted-foreground font-normal">({judgmentSet.sample.model} on {judgmentSet.sample.platform}, {judgmentSet.sample.recorded || judgmentSet.sample.date})</span>
                  </summary>
                  <pre className="px-3 pb-3 text-[12px] font-mono overflow-x-auto">{JSON.stringify(recorded(judgmentSet.sample), null, 2)}</pre>
                </details>
              )}
            </StepCard>
          )}
        </ol>
      </section>
    </div>
  );
}

// A recorded sample's answer (and spans), without who recorded it, which the summary says.
function recorded(sample) {
  const { model, platform, recorded: when, date, ...answer } = sample;
  return answer.response || answer;
}

function StepCard({ n, step, children }) {
  return (
    <li className="rounded-2xl border border-border bg-card p-4 sm:p-5" aria-labelledby={`step-${step.id}`}>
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
