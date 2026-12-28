"use client";

import { useEffect, useMemo, useState } from "react";
import { ExternalLink, FileText } from "lucide-react";
import { CommandCard, ConfigRow, NewMark, PillGroup, StatusBadge } from "@/components/ui";
import { HardwarePicker } from "@/components/HardwarePicker";
import { Logo, ProviderMark } from "@/components/Logo";
import { INSTALL } from "@/lib/router";
import { hardwareState } from "@/lib/hardware";
import { formatQuery, withFormat } from "@/lib/formats";
import { exampleRequest, readiness, requestExamples, serveCommand } from "@/lib/engine";
import { engineSelection, readQuery } from "@/lib/selection";
import { SITE } from "@/lib/site";

const QUERY_KEYS = ["format", "hardware", "target", "replicas", "lang"];
const COUNT = ["No", "One", "Two", "Three", "Four", "Five"];

// A decision model's page: what it is, its format and where it runs, and the commands that serve it.
// The format is part of the model id, so the title, the facts and every command follow it.
export function EngineBuilder({ data, initial }) {
  const [sel, setSel] = useState(initial);
  useEffect(() => setSel(engineSelection(data, readQuery(QUERY_KEYS))), [data]);
  const choose = (patch) => {
    const asked = { ...sel, hardware: sel.hw, ...patch };
    const next = engineSelection(data, asked);
    setSel(next);
    const q = new URLSearchParams(formatQuery(data.dm, next.format));
    q.set("hardware", next.hw);
    if (next.target !== "docker") q.set("target", next.target);
    if (next.replicas > 1) q.set("replicas", String(next.replicas));
    if (next.lang !== "curl") q.set("lang", next.lang);
    window.history.replaceState(null, "", `${window.location.pathname}?${q.toString()}`);
  };

  const dm = useMemo(() => withFormat(data.dm, sel.format), [data, sel.format]);
  const hw = data.hardware[sel.hw];
  const platform = hw?.platform || "cpu";
  const state = hardwareState(dm, hw, data.hardware);
  const examples = useMemo(() => requestExamples(dm), [dm]);
  const questions = Object.keys(exampleRequest(dm).questions).length;
  const where = hw ? (platform === "cpu" ? "CPU" : `${hw.brand} ${hw.displayName}`) : "this hardware";
  const status = state.state === "verified"
    ? `Verified on ${where}`
    : state.state === "unsupported"
      ? `Not supported on ${where}${state.reason ? `: ${state.reason}` : ""}`
      : `Not yet verified on ${where}${state.reason ? ` · ${state.reason}` : ""}`;
  const badge = <StatusBadge state={state.state}>{status}</StatusBadge>;

  const steps = [
    { id: "install", title: "Install vllm-sr", summary: "It runs the decision model in the Router's image.", code: INSTALL },
    {
      id: "serve",
      title: `Serve ${dm.title}`,
      summary: sel.target === "kubernetes"
        ? "It deploys the Engine with Helm in kubectl's namespace; open weights at a pinned revision, no credentials."
        : "Open weights at a pinned revision, no credentials; it prints the endpoint and model ID when ready.",
      code: serveCommand(dm, platform, { target: sel.target, replicas: sel.replicas }),
      badge,
      views: [{ id: "curl", label: "cURL", code: `${readiness()}\n\n${examples.curl}`, note: "The readiness check, then the request below." }],
      note: sel.target === "docker" ? "Add --dashboard for a playground in the browser." : null,
    },
    { id: "ready", title: "Check it's ready", summary: "The Engine lists the models it serves once they're loaded.", code: readiness() },
    { id: "ask", title: "Ask", summary: `${COUNT[questions]} questions about one text, in one request.` },
  ];

  return (
    <>
      <ModelHeader dm={dm} />
      <div className="space-y-6">
        <section aria-labelledby="choose" className="rounded-2xl border border-border divide-y divide-border bg-card">
          <h2 id="choose" className="sr-only">Choose your setup</h2>
          <ConfigRow id="row-format" label="Format">
            <PillGroup
              label="Format"
              value={sel.format}
              onChange={(format) => choose({ format })}
              options={dm.formats.map((f) => ({ id: f.id, f }))}
              renderOption={({ f }) => (
                <>
                  <span className="font-semibold">{f.label}</span>
                  {f.memoryGib && <span className="ml-1.5 font-mono text-muted-foreground"><span className="sr-only">, needs </span>{f.memoryGib} GiB</span>}
                </>
              )}
            />
          </ConfigRow>
          <ConfigRow id="row-hw" label="Hardware">
            <HardwarePicker hardware={data.hardware} dm={dm} value={sel.hw} onChange={(id) => choose({ hardware: id })} lockUnsupported />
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
              onChange={(replicas) => choose({ replicas })}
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
                {step.id === "ask" ? (
                  <>
                    <CommandCard
                      code={examples[sel.lang]}
                      language={sel.lang === "curl" ? "shell" : sel.lang}
                      tabs={[{ id: "curl", label: "curl" }, { id: "python", label: "Python" }, { id: "typescript", label: "TypeScript" }]}
                      active={sel.lang}
                      onTab={(lang) => choose({ lang })}
                      label="Request in"
                    />
                    <p className="mt-2 text-[12px] text-muted-foreground">
                      What comes back: <a href={SITE.responseFormatDocs} className="text-accent-text underline underline-offset-2">the response format</a> in the System One API reference.
                    </p>
                  </>
                ) : (
                  <CommandCard code={step.code} badge={step.badge} note={step.note} views={step.views} />
                )}
              </StepCard>
            ))}
          </ol>
        </section>
      </div>
    </>
  );
}

function ModelHeader({ dm }) {
  const [org, name] = dm.id.includes("/") ? dm.id.split("/") : [null, dm.id];
  const facts = [
    ["Parameters", dm.parameters],
    ["Reads", dm.modalities.join(", ")],
    ["Answers", [...dm.questionTypes, ...dm.apiQuestionTypes].join(", ")],
    ["Revision", dm.revision && <code className="font-mono text-[12px]">{dm.revision}</code>],
  ].filter(([, v]) => v);
  return (
    <>
      <header className="mb-6 flex items-start gap-4">
        <ProviderMark provider={dm.provider} size={44} className="mt-0.5" />
        <div className="min-w-0 flex-1">
          <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">Decision model · {dm.familyTitle}</p>
          <h1 className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-2xl sm:text-[32px] font-semibold tracking-tight font-mono leading-tight">
            <span className="min-w-0 break-words">{org && <span className="text-muted-foreground font-normal">{org}/<wbr /></span>}{name}</span>
            {dm.isNew && <NewMark size="lg" />}
          </h1>
          <p className="text-[15px] text-muted-foreground mt-1 max-w-3xl">{dm.description}</p>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 mt-3 text-xs">
            <a href={`https://huggingface.co/${dm.id}`} className="inline-flex items-center gap-1.5 text-muted-foreground hover:text-accent-text">
              <Logo id="huggingface" size={13} /> View on Hugging Face <ExternalLink size={10} aria-hidden />
            </a>
            <a href={`${SITE.repo}/blob/main/recipes/${dm.source}`} className="inline-flex items-center gap-1 text-muted-foreground hover:text-accent-text">
              <FileText size={12} aria-hidden /> recipes/{dm.source}
            </a>
            {dm.provider.homepage && (
              <a href={dm.provider.homepage} className="inline-flex items-center gap-1 text-muted-foreground hover:text-accent-text">
                {dm.provider.name} <ExternalLink size={10} aria-hidden />
              </a>
            )}
          </div>
        </div>
      </header>

      <section aria-labelledby="facts" className="mb-6 rounded-2xl border border-border bg-muted/30 px-4 py-3">
        <h2 id="facts" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest mb-2">Facts, from the runtime catalog</h2>
        <dl className="grid grid-cols-[max-content_1fr] gap-x-6 gap-y-1 text-[13px]">
          {facts.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-muted-foreground">{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
      </section>
    </>
  );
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
