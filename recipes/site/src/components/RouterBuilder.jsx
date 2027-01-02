"use client";
// A recipe's page after its title: how it routes in the chosen style, then what to run. The style
// changes the map; the hardware, the decision model and the agent change only the commands.

import { useEffect, useMemo, useState } from "react";
import { ArrowRight, Download, Link2 } from "lucide-react";
import { Command, CopyButton, Disclosure, Field, RunSteps, RunSection, Segmented, Select, StateIcon, StepItem, TITLE } from "@/components/ui";
import { DecisionTable, RecipeMap } from "@/components/RecipeMap";
import { Logo } from "@/components/Logo";
import { STATES, byBrand, hardwareOption, hardwareState } from "@/lib/hardware";
import { modelLogo, modelTitle } from "@/lib/logos";
import {
  SITE_URL, configFile, decisionModelFor, eligibleDecisionModels, fitNote, recipePath, recipeQuery, recommendations,
  routerSteps, vllmRecipeUrl,
} from "@/lib/router";
import { readQuery, routerSelection } from "@/lib/selection";

const QUERY_KEYS = ["style", "decision_model", "hardware", "harness"];

export function RouterBuilder({ data, initial, children }) {
  const [sel, setSel] = useState(initial);
  useEffect(() => {
    const opened = routerSelection(data, readQuery(QUERY_KEYS));
    setSel(opened);
    // Keep the address in sync with any substitution made when opening a link.
    if (opened.styleRenamedFrom || opened.switchedFrom) window.history.replaceState(null, "", `${recipePath(data.recipe.id)}?${recipeQuery(data, opened)}`);
  }, [data]);

  // Commands always carry the production link; the CLI reads only its path and query.
  const result = useMemo(() => routerSteps(data, sel, SITE_URL), [data, sel]);
  const choose = (patch) => {
    const next = { ...sel, ...patch };
    if (patch.pack) delete next.styleRenamedFrom;
    delete next.switchedFrom;
    if (patch.hw) {
      next.dm = decisionModelFor(data, patch.hw, sel.dm);
      if (sel.dm && next.dm !== sel.dm) next.switchedFrom = sel.dm;
    }
    setSel(next);
    if (patch.target) return;
    window.history.replaceState(null, "", `${recipePath(data.recipe.id)}?${recipeQuery(data, next)}`);
  };

  const dm = data.decisionModels[sel.dm];
  const hw = data.hardware[sel.hw];
  const pack = data.packs[sel.pack];
  const state = hardwareState(dm, hw, data.hardware);
  const fitting = eligibleDecisionModels(data, sel.hw);
  const hidden = Object.keys(data.decisionModels).length - fitting.length;
  const previous = data.decisionModels[sel.switchedFrom];
  const steps = sel.target === "kubernetes" ? result?.kubernetes : result?.docker;

  return (
    <>
      <div className="wrap">
        <div className="mb-12 flex flex-wrap items-center gap-x-7 gap-y-4 lg:mb-14">
          <Segmented label="Recommended models" value={sel.pack} onChange={(id) => choose({ pack: id })} options={data.recipe.packs.map((id) => ({ id, label: data.packs[id].title }))} />
          <p className="text-[15px] text-muted-foreground" aria-live="polite">
            {sel.styleRenamedFrom ? `Links with style=${sel.styleRenamedFrom} open ${pack?.title}, its new name.` : pack?.summary}
          </p>
        </div>
        <RecipeMap data={data} pack={sel.pack} />
      </div>

      <RunSection title="Run it." className="mt-24 lg:mt-32" side={(
        <>
          <Field label="Hardware">
            <Select
              label="Hardware the decision model runs on"
              value={sel.hw}
              onChange={(id) => choose({ hw: id })}
              className="w-full"
              groups={byBrand(data.hardware).map(([brand, list]) => ({ label: brand, options: list.map((h) => hardwareOption(dm, h, data.hardware)) }))}
            />
          </Field>
          <Field label="Decision model">
            {dm ? <Select
              label="Decision model"
              value={sel.dm}
              onChange={(id) => choose({ dm: id })}
              className="w-full"
              groups={byFamily(fitting).map(([family, list]) => ({
                label: family,
                options: list.map((m) => ({
                  id: m.id,
                  label: [m.title, m.isNew ? "new" : null, m.parameters, m.id === data.recipe.decisionModelDefaults?.[hw?.platform === "cpu" ? "cpu" : "gpu"] ? "default" : null].filter(Boolean).join(" · "),
                })),
              }))}
            /> : <p>None available</p>}
            {dm && <p className="mt-3 flex gap-2.5 text-small text-muted-foreground" aria-live="polite">
              <StateIcon state={state.state} size={16} className="mt-[3px]" />
              <span>
                <span className={state.state === "verified" ? "text-verified" : "text-foreground"}>{STATES[state.state].label}{state.state === "verified" ? ` on ${hw?.displayName}` : ""}.</span>{" "}
                {state.reason ? `${state.reason}. ` : ""}{previous ? `Switched from ${previous.title} to ${dm.title}. ${hardwareState(previous, hw).reason || fitNote(previous, hw)}` : fitNote(dm, hw)}
                {hidden > 0 && <span className="block mt-1">{hidden} {hidden === 1 ? "model is" : "models are"} unavailable on {hw?.displayName}.</span>}
              </span>
            </p>}
          </Field>
          <Field label="Your agent">
            <Agents harnesses={data.recipe.harnesses.map((id) => data.harnesses[id]).filter(Boolean)} value={sel.harness} onChange={(harness) => choose({ harness })} />
          </Field>
        </>
      )}>
        {result ? (
          <>
            <RunSteps target={sel.target} onTarget={(target) => choose({ target })} aside={<CopyButton text={result.link} label="Copy the link to this setup" icon={Link2} />}>
              {steps.map((step, i) => <Step key={`${sel.target}-${step.id}`} n={i + 1} step={step} />)}
            </RunSteps>
            <p className="mt-14 flex flex-wrap items-center gap-x-8 gap-y-3 border-t border-border pt-7 text-[15px]">
              <a href={configFile(data.recipe.id)} download="config.yaml" className="inline-flex items-center gap-2 font-semibold text-accent-text hover:underline"><Download size={16} aria-hidden /> config.yaml with the defaults</a>
              <span className="text-muted-foreground"><code className="font-mono text-[13.5px]">vllm-sr recipe export &apos;&lt;link&gt;&apos;</code> writes it for this setup.</span>
            </p>
          </>
        ) : (
          <p role="status">No decision model can run on {hw?.displayName}. Choose different hardware to get a launch command.</p>
        )}
      </RunSection>

      <div className="wrap py-24 lg:py-32">
        <section aria-labelledby="models-title">
          <h2 id="models-title" className={TITLE}>The models it starts with.</h2>
          <p className="mt-5 text-lead text-muted-foreground">{pack?.title}. Keep them or pick others in the Dashboard.</p>
          <Recommendations rows={recommendations(data, sel.pack)} hw={sel.hw} />
        </section>
        <div className="mt-20 lg:mt-28">
          <Disclosure title="Every decision, its rule and its step"><DecisionTable data={data} pack={sel.pack} /></Disclosure>
          {children}
        </div>
      </div>
    </>
  );
}

function byFamily(models) {
  const out = new Map();
  for (const m of models) out.set(m.familyTitle, [...(out.get(m.familyTitle) || []), m]);
  return [...out];
}

function Agents({ harnesses, value, onChange }) {
  return (
    <ul className="-mx-2.5 grid grid-cols-2 gap-1" aria-label="Your agent">
      {harnesses.map((h) => (
        <li key={h.id}>
          <button
            type="button"
            aria-pressed={h.id === value}
            onClick={() => onChange(h.id)}
            className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2.5 text-left text-[15px] transition-colors ${h.id === value ? "bg-muted text-foreground" : "text-muted-foreground hover:text-foreground"}`}
          >
            <Logo id={h.id} size={18} /> <span className="truncate">{h.title}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

function Step({ n, step }) {
  const [alt, setAlt] = useState(false);
  const code = alt && step.alternative ? step.alternative.code : step.code;
  const notes = [
    step.verified === true && "connect's Router check passes for this recipe and style.",
    step.verified === false && "connect's Router check still reports something missing for this recipe and style.",
    step.launch && <><code className="font-mono text-[14px] text-foreground">{step.launch}</code> starts it on the Router for one session, changing none of its settings.</>,
    step.undo && <><code className="font-mono text-[14px] text-foreground">{step.undo}</code> restores its settings exactly.</>,
    step.verifiedWith?.length > 0 && `Tested with ${step.verifiedWith.join(", ")}.`,
  ].filter(Boolean);
  return (
    <StepItem
      n={n}
      title={step.title}
      summary={step.summary}
      aside={step.alternative && <Segmented small label="Install with" options={[{ id: "main", label: "curl" }, { id: "alt", label: "pip" }]} value={alt ? "alt" : "main"} onChange={(id) => setAlt(id === "alt")} />}
    >
        {code && <Command code={code} label={`Copy: ${step.title}`} dense={step.id === "ask"} />}
        {step.checklist && (
          <ul className="mt-6 grid max-w-[46rem] gap-x-10 gap-y-6 sm:grid-cols-2">
            {step.checklist.map(([name, text]) => <li key={name}><p className="font-semibold">{name}</p><p className="mt-1 text-[15px] text-muted-foreground">{text}</p></li>)}
          </ul>
        )}
        {step.tier === "manual" && <Manual step={step} />}
        {notes.length > 0 && <ul className="mt-5 max-w-[42rem] space-y-1.5 text-[15px] text-muted-foreground">{notes.map((x, i) => <li key={i}>{x}</li>)}</ul>}
        {(step.support || step.docs) && (
          <p className="mt-5 flex flex-wrap gap-x-7 gap-y-2">
            {step.support && <a href={`/harnesses/${step.support.harness}/`} className="go">{step.support.done} of {step.support.applicable} support checks done <ArrowRight size={15} aria-hidden /></a>}
            {step.docs && <a href={step.docs} className="go">Its guide <ArrowRight size={15} aria-hidden /></a>}
          </p>
        )}
    </StepItem>
  );
}

function Recommendations({ rows, hw }) {
  return (
    <ul className="mt-10 border-t border-border lg:mt-12">
      {[...rows].reverse().map(({ level, models }) => (
        <li key={level.id} className="grid gap-x-12 gap-y-4 border-b border-border py-6 lg:grid-cols-[minmax(0,4fr)_minmax(0,9fr)]">
          <div>
            <p className="text-head font-semibold">{level.title}</p>
            <p className="mt-1 max-w-xs text-[15px] text-muted-foreground">{level.description}</p>
          </div>
          <ul className="grid gap-x-12 gap-y-4 sm:grid-cols-2">
            {models.map((m) => {
              const logo = modelLogo(m.id);
              return (
                <li key={m.id} className="flex items-start gap-3">
                  {logo && <Logo id={logo} size={20} className="mt-[3px]" />}
                  <span className="min-w-0">
                    {m.hfId
                      ? <a href={vllmRecipeUrl(m.hfId, hw)} className="block truncate text-[17px] font-semibold underline decoration-border-strong underline-offset-4 hover:decoration-current">{modelTitle(m.id, m.hfId)}</a>
                      : <span className="block text-[17px] font-semibold">{modelTitle(m.id)}</span>}
                    <span className="mt-0.5 block text-[15px] text-muted-foreground">{m.hfId ? `vLLM, port ${m.port}` : `${providerTitle(m.provider)} API`}</span>
                  </span>
                </li>
              );
            })}
          </ul>
        </li>
      ))}
    </ul>
  );
}

const PROVIDERS = { anthropic: "Anthropic", openai: "OpenAI", gemini: "Gemini", vllm: "vLLM" };
function providerTitle(id) {
  return PROVIDERS[id] || id;
}

function Manual({ step }) {
  return (
    <div className="mt-5 space-y-5">
      {step.steps.length > 0 && <ol className="max-w-[40rem] list-decimal space-y-1.5 pl-5 text-[15px] text-muted-foreground">{step.steps.map((s) => <li key={s}>{s}</li>)}</ol>}
      <dl className="grid grid-cols-[max-content_1fr] gap-x-6 gap-y-1.5 text-[15px]">
        <dt className="text-muted-foreground">Base URL</dt><dd className="break-all font-mono text-[13.5px] leading-[1.7]">{step.settings.baseUrl}</dd>
        <dt className="text-muted-foreground">Model</dt><dd className="font-mono text-[13.5px] leading-[1.7]">{step.settings.model}</dd>
        <dt className="text-muted-foreground">API key</dt><dd>any value, unless your Router requires one</dd>
      </dl>
      {step.file && <><p className="font-mono text-[13px] text-muted-foreground">{step.file.path}</p><Command code={step.file.content} language={step.file.language} label={`Copy ${step.file.path}`} /></>}
    </div>
  );
}
