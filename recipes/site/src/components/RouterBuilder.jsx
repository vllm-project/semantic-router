"use client";

import { useEffect, useMemo, useState } from "react";
import { Download, ExternalLink, Link2 } from "lucide-react";
import { CommandCard, ConfigRow, CopyButton, PillGroup, StatusDot, Tabs } from "@/components/ui";
import { LevelBadge } from "@/components/support";
import {
  SITE_URL, configFile, decisionModelFor, fitNote, harnessVerified, memoryFit, platformOf, providerName, recipePath, recipeQuery,
  routerSteps, verification, vllmRecipeUrl,
} from "@/lib/router";
import { readQuery, routerSelection } from "@/lib/selection";
import { familyTitle } from "@/lib/site";

const QUERY_KEYS = ["style", "decision_model", "hardware", "harness"];

export function RouterBuilder({ data, initial }) {
  const [sel, setSel] = useState(initial);
  const [switched, setSwitched] = useState(null);
  useEffect(() => setSel(routerSelection(data, readQuery(QUERY_KEYS))), [data]);

  // Commands always carry the production link; the CLI reads only its path and query.
  const result = useMemo(() => routerSteps(data, sel, SITE_URL), [data, sel]);
  const choose = (patch) => {
    const next = { ...sel, ...patch };
    setSwitched(null);
    // New hardware the decision model doesn't fit moves it to one that does, and says so.
    if (patch.hw && !memoryFit(data.decisionModels[next.dm], data.hardware[patch.hw]).ok) {
      setSwitched({ from: data.decisionModels[next.dm]?.title, note: fitNote(data.decisionModels[next.dm], data.hardware[patch.hw]) });
      next.dm = decisionModelFor(data, patch.hw);
    }
    setSel(next);
    if (patch.target) return;
    window.history.replaceState(null, "", `${recipePath(data.recipe.id)}?${recipeQuery(data, next)}`);
  };

  const dm = data.decisionModels[sel.dm];
  const platform = platformOf(data, sel.hw);
  const families = useMemo(() => {
    const groups = new Map();
    for (const m of Object.values(data.decisionModels)) {
      if (!groups.has(m.family)) groups.set(m.family, []);
      groups.get(m.family).push(m);
    }
    return [...groups];
  }, [data.decisionModels]);
  const brands = useMemo(() => {
    const groups = new Map();
    for (const h of Object.values(data.hardware)) {
      const key = h.platform === "cpu" ? "CPU" : h.brand;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(h);
    }
    return [...groups];
  }, [data.hardware]);
  const harnessTiers = [
    { id: "command", label: "One command", ids: data.recipe.harnesses.filter((id) => data.harnesses[id]?.connect) },
    { id: "manual", label: "Manual settings", ids: data.recipe.harnesses.filter((id) => !data.harnesses[id]?.connect) },
  ].filter((t) => t.ids.length);
  const steps = sel.target === "kubernetes" ? result.kubernetes : result.docker;
  const hw = data.hardware[sel.hw];
  const fit = memoryFit(dm, hw);

  return (
    <div className="space-y-6">
      <section aria-labelledby="choose" className="rounded-xl border border-border divide-y divide-border bg-card">
        <h2 id="choose" className="sr-only">Choose your setup</h2>
        <ConfigRow id="row-pack" label="Models" hint={data.packs[sel.pack]?.summary}>
          <PillGroup
            label="Recommended models"
            value={sel.pack}
            onChange={(pack) => choose({ pack })}
            options={data.recipe.packs.map((id) => ({ id, label: data.packs[id].title, title: data.packs[id].description }))}
            renderOption={(o) => <span className="font-semibold">{o.label}</span>}
          />
        </ConfigRow>
        <ConfigRow
          id="row-dm"
          label="Decision model"
          hint={
            <>
              {dm?.description}
              {fitNote(dm, hw) && <span className={`block mt-1 ${fit.warn ? "text-amber-700 dark:text-amber-400" : ""}`} aria-live="polite">{fitNote(dm, hw)}</span>}
              {switched && <span className="block mt-1 text-amber-700 dark:text-amber-400" aria-live="polite">Switched from {switched.from}: {switched.note}</span>}
            </>
          }
        >
          <div className="space-y-1.5">
            {families.map(([family, models]) => (
              <div key={family} className="flex flex-wrap items-center gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground w-16 shrink-0">{familyTitle(family)}</span>
                <PillGroup
                  label={`${familyTitle(family)} decision models`}
                  value={sel.dm}
                  onChange={(id) => choose({ dm: id })}
                  options={models.map((m) => {
                    const f = memoryFit(m, hw);
                    return { id: m.id, m, warn: f.warn, disabled: !f.ok, title: [m.description, fitNote(m, hw)].filter(Boolean).join(" ") };
                  })}
                  renderOption={(o) => (
                    <>
                      <StatusDot status={verification(o.m, platform)} className="mr-1.5" />
                      <span className="font-mono font-semibold">{o.m.title}</span>
                      {o.m.parameters && <span className={`ml-1.5 font-mono ${o.warn ? "text-amber-700 dark:text-amber-400" : "text-muted-foreground"}`}>{o.m.parameters}</span>}
                      {o.id === data.recipe.defaultDecisionModel && <span className="ml-1.5 text-[10px] uppercase tracking-wider text-vsr-blue-strong dark:text-vsr-blue">default</span>}
                    </>
                  )}
                />
              </div>
            ))}
          </div>
        </ConfigRow>
        <ConfigRow
          id="row-hw"
          label="Hardware"
          hint={<>The hardware for the decision model, and the one the vLLM recipes links below open on. <StatusDot status="verified" className="mx-1 align-middle" /> {dm?.title} is verified there.</>}
        >
          <div className="space-y-1.5">
            {brands.map(([brand, profiles]) => (
              <div key={brand} className="flex flex-wrap items-center gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground w-14 shrink-0">{brand}</span>
                <PillGroup
                  label={`${brand} hardware`}
                  value={sel.hw}
                  onChange={(hw) => choose({ hw })}
                  options={profiles.map((h) => ({ id: h.id, h, title: h.description || h.displayName }))}
                  renderOption={(o) => (
                    <>
                      <StatusDot status={verification(dm, o.h.platform)} className="mr-1.5" />
                      <span className="font-semibold">{o.h.displayName}</span>
                      {o.h.perGpuGb > 0 && <span className="text-muted-foreground ml-1.5 font-mono">{o.h.perGpuGb}G/GPU</span>}
                    </>
                  )}
                />
              </div>
            ))}
          </div>
        </ConfigRow>
        {harnessTiers.length > 0 && (
          <ConfigRow
            id="row-harness"
            label="Harness"
            hint={data.connect && <><StatusDot status="verified" className="mr-1 align-middle" /> connect&apos;s Router check finds nothing missing for this recipe and style.</>}
          >
            <div className="space-y-1.5">
              {harnessTiers.map((tier) => (
                <div key={tier.id} className="flex flex-wrap items-center gap-2">
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground w-28 shrink-0">{tier.label}</span>
                  <PillGroup
                    label={`${tier.label} harnesses`}
                    value={sel.harness}
                    onChange={(harness) => choose({ harness })}
                    options={tier.ids.map((id) => ({ id, h: data.harnesses[id], verified: harnessVerified(data, sel.pack, id) }))}
                    renderOption={(o) => (
                      <>
                        <StatusDot status={o.verified ? "verified" : null} className="mr-1.5" />
                        <span className="font-semibold">{o.h.title}</span>
                        {o.h.level === "preview" && <span className="ml-1.5 text-amber-700 dark:text-amber-400">Preview</span>}
                      </>
                    )}
                  />
                </div>
              ))}
            </div>
          </ConfigRow>
        )}
      </section>

      <section aria-labelledby="link-title" className="rounded-xl border border-vsr-blue/30 bg-vsr-blue/5 px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <h2 id="link-title" className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground inline-flex items-center gap-1.5">
            <Link2 size={12} aria-hidden /> Recipe link
          </h2>
          <span className="text-[12px] text-muted-foreground">what <code className="font-mono">--recipe</code> takes; it never carries endpoints or keys</span>
          <CopyButton text={result.link} label="Copy link" className="ml-auto" />
        </div>
        <p className="mt-1.5 font-mono text-[12px] break-all">{result.link}</p>
      </section>

      <section aria-labelledby="steps">
        <div className="flex flex-wrap items-center gap-3 mb-3">
          <h2 id="steps" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest">Run it</h2>
          <Tabs
            label="Deployment target"
            tabs={[{ id: "docker", label: "Docker" }, { id: "kubernetes", label: "Kubernetes" }]}
            active={sel.target}
            onChange={(target) => choose({ target })}
          />
        </div>
        <ol className="space-y-4">
          {steps.map((step, i) => <Step key={step.id} n={i + 1} step={step} data={data} sel={sel} />)}
        </ol>
        <p className="mt-4 text-[12px] text-muted-foreground flex flex-wrap items-center gap-x-3 gap-y-1">
          <a href={configFile(data.recipe.id)} download="config.yaml" className="inline-flex items-center gap-1 text-vsr-blue-strong dark:text-vsr-blue hover:underline">
            <Download size={12} aria-hidden /> config.yaml with this recipe&apos;s defaults
          </a>
          <span>
            For this selection, <code className="font-mono">vllm-sr recipe export &apos;&lt;link&gt;&apos; --output config.yaml</code> writes it,
            with provider placeholders.
          </span>
        </p>
      </section>
    </div>
  );
}

function StepShell({ n, step, children }) {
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

function Step({ n, step, data, sel }) {
  const [alt, setAlt] = useState(false);
  return (
    <StepShell n={n} step={step}>
      <div className="space-y-3">
        {step.code && (
          <CommandCard
            code={alt && step.alternative ? step.alternative.code : step.code}
            tabs={step.alternative ? [{ id: "main", label: "curl" }, { id: "alt", label: "pip" }] : null}
            active={alt ? "alt" : "main"}
            onTab={(id) => setAlt(id === "alt")}
            label="Install with"
          />
        )}
        {step.checklist && (
          <ol className="list-decimal pl-5 space-y-1.5 text-[13px] leading-snug">
            {step.checklist.map((item) => <li key={item}>{item}</li>)}
          </ol>
        )}
        {step.recommendations && <Recommendations rows={step.recommendations} hw={sel.hw} pack={data.packs[sel.pack]} />}
        {step.tier === "manual" && <ManualConnect step={step} />}
        {(step.undo || step.launch || step.verifiedWith?.length > 0 || step.verified !== undefined) && (
          <ul className="text-[12px] text-muted-foreground space-y-0.5">
            {step.verified === true && <li className="text-verified inline-flex items-center gap-1.5"><StatusDot status="verified" /> connect&apos;s Router check passes for this recipe and style.</li>}
            {step.verified === false && <li>connect&apos;s Router check still reports something missing for this recipe and style.</li>}
            {step.launch && <li><code className="font-mono">{step.launch}</code> starts it on the Router for one session, changing none of its settings.</li>}
            {step.undo && <li><code className="font-mono">{step.undo}</code> restores its settings exactly.</li>}
            {step.verifiedWith?.length > 0 && <li>Tested with {step.verifiedWith.join(", ")}.</li>}
          </ul>
        )}
        {(step.support || step.docs) && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px]">
            {step.support && (
              <a href={`/harnesses/${step.support.harness}/`} className="inline-flex items-center gap-1.5 text-vsr-blue-strong dark:text-vsr-blue hover:underline">
                <span className="sr-only">{step.support.title} support:</span>
                <LevelBadge level={step.support.level} />
                {step.support.done} of {step.support.applicable} support checks done
              </a>
            )}
            {step.docs && (
              <a href={step.docs} className="inline-flex items-center gap-1 text-vsr-blue-strong dark:text-vsr-blue hover:underline">
                Harness guide <ExternalLink size={11} aria-hidden />
              </a>
            )}
          </div>
        )}
      </div>
    </StepShell>
  );
}

function Recommendations({ rows, hw, pack }) {
  return (
    <div className="overflow-x-auto rounded-lg border border-border">
      <table className="w-full text-[13px]">
        <caption className="text-left px-3 pt-2 text-[11px] uppercase tracking-wider text-muted-foreground font-semibold">
          {pack?.title} recommends
        </caption>
        <thead className="text-[11px] uppercase tracking-wider text-muted-foreground">
          <tr className="border-b border-border">
            <th scope="col" className="text-left font-semibold px-3 py-2">Level</th>
            <th scope="col" className="text-left font-semibold px-3 py-2">Models, first choice first</th>
            <th scope="col" className="text-left font-semibold px-3 py-2">Through</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {rows.map(({ level, models }) => (
            <tr key={level.id}>
              <th scope="row" className="text-left font-medium px-3 py-2 align-top whitespace-nowrap" title={level.description}>{level.title}</th>
              <td className="px-3 py-2 align-top">
                {models.map((m) => (
                  <div key={m.id} className="font-mono text-[12px]">
                    {m.hfId ? (
                      <a href={vllmRecipeUrl(m.hfId, hw)} className="text-vsr-blue-strong dark:text-vsr-blue hover:underline">{m.hfId}</a>
                    ) : m.id}
                  </div>
                ))}
              </td>
              <td className="px-3 py-2 align-top text-muted-foreground text-[12px]">
                {models.map((m) => <div key={m.id}>{m.hfId ? `vLLM, port ${m.port}` : `${providerName(m.provider)} API`}</div>)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ManualConnect({ step }) {
  return (
    <div className="space-y-3">
      {step.steps.length > 0 && (
        <ol className="list-decimal pl-5 space-y-1 text-[13px] leading-snug">
          {step.steps.map((s) => <li key={s}>{s}</li>)}
        </ol>
      )}
      <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-[13px] rounded-lg border border-border p-3">
        <dt className="text-muted-foreground">Base URL</dt><dd className="font-mono text-[12px] break-all">{step.settings.baseUrl}</dd>
        <dt className="text-muted-foreground">Model</dt><dd className="font-mono text-[12px]">{step.settings.model}</dd>
        <dt className="text-muted-foreground">API key</dt><dd className="text-[12px]">any value, unless your Router requires one</dd>
      </dl>
      {step.file && (
        <CommandCard
          code={step.file.content}
          language={step.file.language}
          header={<span className="font-mono text-[12px] text-[var(--command-fg)]/70">{step.file.path}</span>}
        />
      )}
    </div>
  );
}
