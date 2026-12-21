"use client";

import { useEffect, useMemo, useState } from "react";
import { CircleCheck, Download, ExternalLink, Link2, TriangleExclamationPoint } from "lucide-react";
import { CommandCard, ConfigRow, CopyButton, PillGroup, StatusBadge, Tabs } from "@/components/ui";
import { LevelBadge } from "@/components/support";
import { HardwarePicker, recordUrl } from "@/components/HardwarePicker";
import { RecipeDiagram } from "@/components/RecipeDiagram";
import { Logo } from "@/components/Logo";
import { hardwareState } from "@/lib/hardware";
import { modelLogo, modelTitle, providerLogo } from "@/lib/logos";
import {
  SITE_URL, configFile, decisionModelFor, fitNote, harnessVerified, memoryFit, recipePath, recipeQuery,
  routerSteps, vllmRecipeUrl,
} from "@/lib/router";
import { readQuery, routerSelection } from "@/lib/selection";
import { SITE } from "@/lib/site";

const QUERY_KEYS = ["style", "decision_model", "hardware", "harness"];

function scoreText(score) {
  return score && score.passed != null && score.total ? `${score.passed}/${score.total}` : null;
}

const PLATFORM_NAMES = { cpu: "CPU", amd: "AMD Instinct", nvidia: "NVIDIA" };
const repoUrl = (path) => `${SITE.repo}/blob/main/${path}`;

// What a model's probe run says about this recipe, for the not-validated warning.
function ScoreLine({ dm, recipe }) {
  const s = dm.score;
  if (scoreText(s)) {
    return (
      <>
        It routes {s.passed} of the recipe&apos;s {s.total} example prompts as written
        {s.date && <> (run {s.date}{s.platform ? ` on ${PLATFORM_NAMES[s.platform] || s.platform}` : ""}{s.record && <>, <a href={repoUrl(s.record)} className="underline underline-offset-2">record</a></>})</>};
        the validated models route all {s.total}.
      </>
    );
  }
  if (s?.notRun) return <>Its probes weren&apos;t run for {recipe}: {s.notRun}.</>;
  return <>Its probes haven&apos;t run for {recipe}.</>;
}

// The distinct marks a style recommends across the recipe's levels, strongest level first.
function styleMarks(data, packId) {
  const pack = data.packs[packId];
  const marks = [];
  for (const level of [...data.recipe.levels].reverse()) {
    for (const id of pack?.levels[level] || []) {
      const logo = modelLogo(id);
      if (logo && !marks.includes(logo)) marks.push(logo);
    }
  }
  return marks.slice(0, 4);
}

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
  const hw = data.hardware[sel.hw];
  const fit = memoryFit(dm, hw);
  const state = hardwareState(dm, hw, data.hardware);
  const models = Object.values(data.decisionModels);
  const validated = models.filter((m) => m.validated);
  const others = models.filter((m) => !m.validated);
  const harnessTiers = [
    { id: "command", label: "One command", ids: data.recipe.harnesses.filter((id) => data.harnesses[id]?.connect) },
    { id: "manual", label: "Manual settings", ids: data.recipe.harnesses.filter((id) => !data.harnesses[id]?.connect) },
  ].filter((t) => t.ids.length);
  const steps = sel.target === "kubernetes" ? result.kubernetes : result.docker;
  const dmOption = (m) => {
    const s = hardwareState(m, hw, data.hardware);
    const f = memoryFit(m, hw);
    return {
      id: m.id, m, s, warn: f.warn,
      disabled: !f.ok,
      muted: !m.validated,
      title: [m.description, s.state === "unsupported" ? s.reason : fitNote(m, hw), m.score?.notRun && `Probes not run: ${m.score.notRun}.`].filter(Boolean).join(" "),
    };
  };
  const dmPill = (o) => (
    <>
      <span className="font-mono font-semibold">{o.m.title}</span>
      {o.m.parameters && <span className={`ml-1.5 font-mono ${o.warn ? "text-warn" : "text-muted-foreground"} ${o.m.validated ? "" : "hidden sm:inline"}`}>{o.m.parameters}</span>}
      {!o.m.validated && (
        <span className="ml-1.5 font-mono text-warn" title="Example prompts it routes as the recipe expects">{scoreText(o.m.score) || "not run"}</span>
      )}
      {o.m.validated && scoreText(o.m.score) && <span className="ml-1.5 font-mono text-verified">{scoreText(o.m.score)}</span>}
      {o.id === data.recipe.decisionModelDefaults?.cpu && <span className="ml-1.5 text-[10px] uppercase tracking-wider text-accent-text">CPU default</span>}
      {o.id === data.recipe.decisionModelDefaults?.gpu && <span className="ml-1.5 text-[10px] uppercase tracking-wider text-accent-text">GPU default</span>}
    </>
  );

  return (
    <div className="space-y-6">
      <RecipeDiagram data={data} pack={sel.pack} />

      <section aria-labelledby="choose" className="rounded-2xl border border-border divide-y divide-border bg-card">
        <h2 id="choose" className="sr-only">Choose your setup</h2>
        <ConfigRow id="row-pack" label="Models" hint={data.packs[sel.pack]?.summary}>
          <PillGroup
            label="Recommended models"
            value={sel.pack}
            onChange={(pack) => choose({ pack })}
            options={data.recipe.packs.map((id) => ({ id, pack: data.packs[id], title: data.packs[id].description }))}
            renderOption={(o) => (
              <>
                <span className="font-semibold">{o.pack.title}</span>
                <span className="ml-2 flex items-center gap-1 text-foreground/80">{styleMarks(data, o.id).map((l) => <Logo key={l} id={l} size={12} />)}</span>
              </>
            )}
          />
        </ConfigRow>
        <ConfigRow
          id="row-dm"
          label="Decision model"
          hint={
            <>
              <span>{dm?.description}</span>
              {fitNote(dm, hw) && <span className={`block mt-1 ${fit.warn ? "text-warn" : ""}`} aria-live="polite">{fitNote(dm, hw)}</span>}
              {switched && <span className="block mt-1 text-warn" aria-live="polite">Switched from {switched.from}: {switched.note}</span>}
            </>
          }
        >
          <div className="space-y-3">
            {validated.length > 0 && (
              <div>
                <div id="dm-validated" className="mb-1.5 inline-flex items-center gap-1.5 text-[10.5px] font-semibold uppercase tracking-wider text-verified">
                  <CircleCheck size={12} aria-hidden /> Validated for this recipe
                </div>
                <PillGroup label="Decision models validated for this recipe" value={sel.dm} onChange={(id) => choose({ dm: id })} options={validated.map(dmOption)} renderOption={dmPill} />
              </div>
            )}
            {others.length > 0 && (
              <div>
                <div className="mb-1.5 text-[10.5px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Not validated for this recipe <span className="normal-case tracking-normal font-normal">· the example prompts each routes as written</span>
                </div>
                <PillGroup label="Decision models not validated for this recipe" value={sel.dm} onChange={(id) => choose({ dm: id })} options={others.map(dmOption)} renderOption={dmPill} />
              </div>
            )}
            {dm && !dm.validated && (
              <p role="note" className="flex gap-2 rounded-lg border border-warn/40 bg-warn/10 px-3 py-2 text-[12px] leading-snug">
                <TriangleExclamationPoint size={14} className="text-warn shrink-0 mt-px" aria-hidden />
                <span>
                  <strong className="font-semibold">{dm.title} isn&apos;t validated for {data.recipe.title}.</strong>{" "}
                  <ScoreLine dm={dm} recipe={data.recipe.title} />{" "}
                  The command still works; the CLI notes that the model isn&apos;t validated.
                </span>
              </p>
            )}
          </div>
        </ConfigRow>
        <ConfigRow id="row-hw" label="Hardware">
          <HardwarePicker hardware={data.hardware} dm={dm} value={sel.hw} onChange={(id) => choose({ hw: id })} />
        </ConfigRow>
        {harnessTiers.length > 0 && (
          <ConfigRow
            id="row-harness"
            label="Harness"
            hint={data.connect && <span className="inline-flex items-center gap-1.5"><CircleCheck size={12} className="text-verified" aria-hidden /> connect&apos;s Router check finds nothing missing for this recipe and style.</span>}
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
                        <Logo id={o.id} size={14} className="mr-1.5" />
                        <span className="font-semibold">{o.h.title}</span>
                        {o.verified && <CircleCheck size={12} className="ml-1.5 text-verified" aria-label="connect's check passes" />}
                        {o.h.level === "preview" && <span className="ml-1.5 text-warn">Preview</span>}
                      </>
                    )}
                  />
                </div>
              ))}
            </div>
          </ConfigRow>
        )}
        <div className="px-4 py-2.5 flex items-center gap-3 bg-muted/30 rounded-b-2xl">
          <span className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground inline-flex items-center gap-1.5 shrink-0 sm:w-32">
            <Link2 size={12} aria-hidden /> Link
          </span>
          <code className="font-mono text-[12px] truncate min-w-0 flex-1" title={result.link}>{result.link}</code>
          <CopyButton text={result.link} label="Copy link" className="shrink-0" />
        </div>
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
          {steps.map((step, i) => <Step key={step.id} n={i + 1} step={step} data={data} sel={sel} dm={dm} hw={hw} state={state} />)}
        </ol>
        <p className="mt-4 text-[12px] text-muted-foreground flex flex-wrap items-center gap-x-3 gap-y-1">
          <a href={configFile(data.recipe.id)} download="config.yaml" className="inline-flex items-center gap-1 text-accent-text hover:underline">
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

// The status a start command carries: the decision model on this hardware, and whether the
// recipe validated it.
function serveBadge(dm, hw, state) {
  const where = hw?.displayName || "this hardware";
  const text = state.state === "verified"
    ? `${dm.title} verified on ${hw?.platform === "cpu" ? "CPU" : `${hw?.brand} ${where}`}`
    : state.state === "unsupported" ? `${dm.title} doesn't run on ${where}` : `${dm.title} not yet verified on ${where}`;
  return (
    <span className="inline-flex flex-wrap items-center gap-x-3 gap-y-1">
      <StatusBadge state={state.state} href={state.state === "verified" ? recordUrl(state.record) : undefined}>{text}</StatusBadge>
      {!dm.validated && <StatusBadge state="warn">Not validated for this recipe</StatusBadge>}
    </span>
  );
}

function Step({ n, step, data, sel, dm, hw, state }) {
  const [alt, setAlt] = useState(false);
  const isStart = step.id === "serve" || step.id === "export";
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
            badge={isStart && dm ? serveBadge(dm, hw, state) : null}
            views={step.curl ? [{ id: "curl", label: "cURL", code: step.curl, note: "Once every decision has a model that answers, ask the Router on the recipe's own model name." }] : []}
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
            {step.verified === true && <li className="text-verified inline-flex items-center gap-1.5"><CircleCheck size={12} aria-hidden /> connect&apos;s Router check passes for this recipe and style.</li>}
            {step.verified === false && <li>connect&apos;s Router check still reports something missing for this recipe and style.</li>}
            {step.launch && <li><code className="font-mono">{step.launch}</code> starts it on the Router for one session, changing none of its settings.</li>}
            {step.undo && <li><code className="font-mono">{step.undo}</code> restores its settings exactly.</li>}
            {step.verifiedWith?.length > 0 && <li>Tested with {step.verifiedWith.join(", ")}.</li>}
          </ul>
        )}
        {(step.support || step.docs) && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px]">
            {step.support && (
              <a href={`/harnesses/${step.support.harness}/`} className="inline-flex items-center gap-1.5 text-accent-text hover:underline">
                <span className="sr-only">{step.support.title} support:</span>
                <LevelBadge level={step.support.level} />
                {step.support.done} of {step.support.applicable} support checks done
              </a>
            )}
            {step.docs && (
              <a href={step.docs} className="inline-flex items-center gap-1 text-accent-text hover:underline">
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
    <div className="overflow-x-auto rounded-xl border border-border">
      <table className="w-full text-[13px]">
        <caption className="text-left px-3 pt-2.5 text-[11px] uppercase tracking-wider text-muted-foreground font-semibold">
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
                {models.map((m) => {
                  const logo = modelLogo(m.id);
                  return (
                    <div key={m.id} className="flex items-center gap-1.5 py-0.5">
                      {logo && <Logo id={logo} size={13} className="text-foreground/80" />}
                      {m.hfId ? (
                        <a href={vllmRecipeUrl(m.hfId, hw)} className="font-mono text-[12px] text-accent-text hover:underline">{m.hfId}</a>
                      ) : (
                        <span className="text-[13px]">{modelTitle(m.id)} <span className="font-mono text-[11px] text-muted-foreground">{m.id}</span></span>
                      )}
                    </div>
                  );
                })}
              </td>
              <td className="px-3 py-2 align-top text-muted-foreground text-[12px]">
                {models.map((m) => {
                  const logo = m.hfId ? "vllm" : providerLogo(m.provider);
                  return (
                    <div key={m.id} className="flex items-center gap-1.5 py-0.5">
                      {logo && <Logo id={logo} size={12} className="text-foreground/70" />}
                      {m.hfId ? `vLLM, port ${m.port}` : `${providerTitle(m.provider)} API`}
                    </div>
                  );
                })}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const PROVIDERS = { anthropic: "Anthropic", openai: "OpenAI", gemini: "Gemini", vllm: "vLLM" };
function providerTitle(id) {
  return PROVIDERS[id] || id;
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
