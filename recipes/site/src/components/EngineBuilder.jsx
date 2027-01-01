"use client";
// A decision model's page after its title: what it is, then its format and hardware beside the
// commands that serve it, and everywhere it runs. The format is part of the model id, so the facts
// and every command follow it.

import { useEffect, useMemo, useState } from "react";
import { ArrowRight } from "lucide-react";
import { Command, Disclosure, Field, RunSteps, RunSection, Segmented, Select, StateIcon, StepItem, TITLE } from "@/components/ui";
import { Logo } from "@/components/Logo";
import { INSTALL } from "@/lib/router";
import { STATES, byBrand, hardwareOption, hardwareState } from "@/lib/hardware";
import { formatQuery, withFormat } from "@/lib/formats";
import { exampleRequest, readiness, requestExamples, serveCommand } from "@/lib/engine";
import { engineSelection, maxReplicas, readQuery } from "@/lib/selection";
import { SITE } from "@/lib/site";

const QUERY_KEYS = ["format", "hardware", "target", "replicas", "lang"];
const COUNT = ["No", "One", "Two", "Three", "Four", "Five"];
const LANGS = [{ id: "curl", label: "curl" }, { id: "python", label: "Python" }, { id: "typescript", label: "TypeScript" }];

export function EngineBuilder({ data, initial, guides }) {
  const [sel, setSel] = useState(initial);
  // The hardware the reader or the link chose; without one, each format shows where it's verified.
  const [hardware, setHardware] = useState(null);
  useEffect(() => {
    const query = readQuery(QUERY_KEYS);
    const opened = engineSelection(data, query);
    setHardware(query.hardware);
    setSel(opened);
    if (opened.loweredFrom) writeUrl(opened, query.hardware);
  }, [data]);
  const choose = (patch) => {
    const asked = { ...sel, hardware, ...patch };
    const next = engineSelection(data, asked);
    setSel(next);
    setHardware(asked.hardware);
    writeUrl(next, asked.hardware);
  };
  const writeUrl = (next, chosen) => {
    const q = new URLSearchParams(formatQuery(data.dm, next.format));
    if (chosen) q.set("hardware", next.hw);
    if (next.target !== "docker") q.set("target", next.target);
    if (next.replicas > 1) q.set("replicas", String(next.replicas));
    if (next.lang !== "curl") q.set("lang", next.lang);
    window.history.replaceState(null, "", `${window.location.pathname}${q.toString() ? `?${q}` : ""}`);
  };

  const dm = useMemo(() => withFormat(data.dm, sel.format), [data, sel.format]);
  const hw = data.hardware[sel.hw];
  const platform = hw?.platform || "cpu";
  const state = hardwareState(dm, hw, data.hardware);
  const examples = useMemo(() => requestExamples(dm), [dm]);
  const questions = Object.keys(exampleRequest(dm).questions).length;
  const replicas = ["1", "2", "4", "8"].filter((n) => Number(n) <= maxReplicas(hw));

  return (
    <>
      <Facts dm={dm} />

      {guides[sel.format] && (
        <div className="wrap mt-10">
          <Disclosure id="tensor-parallelism" title={`Tensor parallelism · ${sel.format.toUpperCase()} on multiple devices`}>
            <div className="max-w-3xl">{guides[sel.format]}</div>
          </Disclosure>
        </div>
      )}

      <RunSection title="Run it." className="mt-20 lg:mt-28" side={(
        <>
          <Field label="Format">
            <Formats formats={data.dm.formats} value={sel.format} onChange={(format) => choose({ format })} />
          </Field>
          <Field label="Hardware">
            <Select
              label="Hardware"
              value={sel.hw}
              onChange={(id) => choose({ hardware: id })}
              className="w-full"
              groups={byBrand(data.hardware).map(([brand, list]) => ({ label: brand, options: list.map((h) => hardwareOption(dm, h, data.hardware, { lock: true })) }))}
            />
            <p className="mt-3 flex gap-2.5 text-small text-muted-foreground" aria-live="polite">
              <StateIcon state={state.state} size={16} className="mt-[3px]" />
              <span>
                <span className={state.state === "verified" ? "text-verified" : "text-foreground"}>{STATES[state.state].label}{state.state === "verified" ? ` on ${hw?.displayName}` : ""}.</span>{" "}
                {state.reason ? `${state.reason}.` : ""}
                {sel.loweredFrom ? ` Replicas lowered from ${sel.loweredFrom} to ${sel.replicas}: it has ${sel.replicas === 1 ? "one GPU" : `${sel.replicas} GPUs`}.` : ""}
              </span>
            </p>
          </Field>
        </>
      )}>
        <RunSteps
          target={sel.target}
          onTarget={(target) => choose({ target })}
          aside={replicas.length > 1 && (
            <Select label="Replicas" value={String(sel.replicas)} onChange={(n) => choose({ replicas: n })} compact
              options={replicas.map((n) => ({ id: n, label: n === "1" ? "1 replica" : `${n} replicas` }))} />
          )}
        >
          <StepItem n={1} title="Install vllm-sr" summary="It runs the decision model in the Router's image."><Command code={INSTALL} label="Copy: Install vllm-sr" /></StepItem>
          <StepItem
            n={2}
            title={`Serve ${dm.title}`}
            summary={sel.target === "kubernetes"
              ? "It deploys the Engine with Helm in kubectl's namespace; open weights at a pinned revision, no credentials."
              : <>Open weights at a pinned revision, no credentials. Add <code className="font-mono text-[14px] text-foreground">--dashboard</code> for a playground in the browser.</>}
          >
            <Command code={serveCommand(dm, platform, { target: sel.target, replicas: sel.replicas })} label={`Copy: Serve ${dm.title}`} />
          </StepItem>
          <StepItem n={3} title="Check it's ready" summary="The Engine lists the models it serves once they're loaded."><Command code={readiness()} label="Copy: Check it's ready" /></StepItem>
          <StepItem n={4} title="Ask" summary={`${COUNT[questions]} questions about one text, in one request.`} aside={<Segmented small label="Request in" options={LANGS} value={sel.lang} onChange={(lang) => choose({ lang })} />}>
            <Command code={examples[sel.lang]} language={sel.lang === "curl" ? "shell" : sel.lang} label="Copy: Ask" dense />
            <p className="mt-5"><a href={SITE.responseFormatDocs} className="go text-[15px]">What comes back <ArrowRight size={15} aria-hidden /></a></p>
          </StepItem>
        </RunSteps>
      </RunSection>

      <WhereItRuns dm={dm} hardware={data.hardware} />
    </>
  );
}

// Each format with the memory it needs; the first is the model's own.
function Formats({ formats, value, onChange }) {
  const onKeyDown = (e) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const next = formats[(formats.findIndex((f) => f.id === value) + step + formats.length) % formats.length];
    onChange(next.id);
    e.currentTarget.querySelector(`[data-id="${next.id}"]`)?.focus();
  };
  return (
    <div role="radiogroup" aria-label="Format" onKeyDown={onKeyDown} className="overflow-hidden rounded-lg border border-border-strong">
      {formats.map((f) => (
        <button
          key={f.id}
          type="button"
          role="radio"
          data-id={f.id}
          aria-checked={f.id === value}
          tabIndex={f.id === value ? 0 : -1}
          onClick={() => onChange(f.id)}
          className={`flex h-12 w-full items-center gap-3.5 border-b border-border px-3.5 text-left transition-colors last:border-0 ${f.id === value ? "bg-muted" : "text-muted-foreground hover:text-foreground"}`}
        >
          <span className={`size-4 shrink-0 rounded-full border ${f.id === value ? "border-[5px] border-accent" : "border-border-strong"}`} aria-hidden />
          <span className="font-semibold">{f.label}</span>
          {f.memoryGib && <span className="ml-auto font-mono text-[14px]"><span className="sr-only">, needs </span>{f.memoryGib} GiB</span>}
        </button>
      ))}
    </div>
  );
}

function Facts({ dm }) {
  const answers = [...dm.questionTypes, ...dm.apiQuestionTypes];
  const facts = [
    ["Model", <a key="id" href={`https://huggingface.co/${dm.id}`} className="inline-flex items-center gap-2 font-mono text-[14px] underline decoration-border-strong underline-offset-4 [overflow-wrap:anywhere] hover:decoration-current"><Logo id="huggingface" size={16} />{dm.id}</a>],
    ["Memory", dm.memoryGib && `${dm.memoryGib} GiB`],
    ["Parameters", dm.parameters],
    ["Reads", dm.modalities.join(", ")],
    ["Answers", answers.join(", ")],
    ["Revision", dm.revision && <code key="rev" className="font-mono text-[14px]">{dm.revision}</code>],
  ].filter(([, v]) => v);
  const list = (className) => (
    <dl className={className}>
      {facts.map(([k, v]) => (
        <div key={k} className="grid grid-cols-[7rem_minmax(0,1fr)] gap-6 border-b border-border py-3.5">
          <dt className="text-muted-foreground">{k}</dt><dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
  // Without a picture the page's head says what the model is for; the facts stand alone.
  if (!dm.cover) return <section aria-label="Facts" className="wrap mt-14 lg:mt-20">{list("grid gap-x-16 border-t border-border lg:grid-cols-2")}</section>;
  return (
    <section aria-label="What it is" className="wrap mt-14 grid gap-x-16 gap-y-10 lg:mt-20 lg:grid-cols-2">
      <p className="text-pretty text-lead text-muted-foreground">{dm.description}</p>
      {list("border-t border-border")}
    </section>
  );
}

function WhereItRuns({ dm, hardware }) {
  return (
    <section aria-labelledby="where" className="wrap py-24 lg:py-32">
      <h2 id="where" className={TITLE}>Where it runs.</h2>
      <div className="mt-10 grid gap-x-12 gap-y-12 md:grid-cols-3 lg:mt-12">
        {byBrand(hardware).map(([brand, list]) => {
          const states = list.map((h) => [h, hardwareState(dm, h)]);
          const none = states.every(([, s]) => s.kind === "build");
          return (
            <div key={brand}>
              <h3 className="border-b border-border pb-4 text-head font-semibold">{brand}</h3>
              {none ? <p className="mt-5 text-muted-foreground">No build for it yet.</p> : (
                <ul className="mt-4">
                  {states.sort((a, b) => ORDER.indexOf(a[1].state) - ORDER.indexOf(b[1].state)).map(([h, s]) => (
                    <li key={h.id} className={`flex items-baseline gap-3 py-1.5 ${s.state === "unsupported" ? "text-muted-foreground" : ""}`} title={s.reason || STATES[s.state].hint}>
                      <StateIcon state={s.state} size={16} className="translate-y-[3px]" />
                      <span>{h.displayName}</span>
                      <span className="ml-auto text-[15px] text-muted-foreground">{s.kind === "memory" ? "Too small" : STATES[s.state].label}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          );
        })}
      </div>
      <p className="mt-16 flex flex-wrap gap-x-8 gap-y-3 text-[15px]">
        <a href={`${SITE.repo}/blob/main/recipes/${dm.source}`} className="go">Its recipe on GitHub <ArrowRight size={16} aria-hidden /></a>
        {dm.provider.homepage && <a href={dm.provider.homepage} className="go">{dm.provider.name} <ArrowRight size={16} aria-hidden /></a>}
      </p>
    </section>
  );
}
const ORDER = ["verified", "unverified", "unsupported"];
