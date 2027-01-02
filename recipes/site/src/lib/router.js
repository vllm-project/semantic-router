// Router mode: the recipe link the CLI takes, and the steps a recipe page shows for one
// selection. Pure, so the static HTML and the client render the same text.

import { runsOn } from "./hardware.js";

export const SITE_URL = "https://recipes.vllm-sr.ai";
export const ROUTER_PORT = 8899;
export const DASHBOARD_PORT = 8700;
export const INSTALL = "curl -fsSL https://vllm-sr.ai/install.sh | bash -s -- --channel dev --no-launch";
export const INSTALL_CLI = "curl -fsSL https://vllm-sr.ai/install.sh | bash -s -- --channel dev --mode cli";
export const INSTALL_PIP = "python3 -m venv .venv && source .venv/bin/activate\npython -m pip install --upgrade --pre vllm-sr";
export const VLLM_RECIPES = "https://recipes.vllm.ai";

export function installCommand(target = "docker") {
  return target === "kubernetes" ? INSTALL_CLI : INSTALL;
}

export function startCommands(recipe, harness) {
  return {
    install: installCommand("docker"),
    serve: `vllm-sr serve --recipe ${recipe.id}`,
    connect: harness.command,
  };
}

export function recipePath(recipeId) {
  return `/r/${recipeId}/`;
}

// connect-x's recipe link: /r/<recipe>?style=&decision_model=&hardware=&v=, keys in that order so
// a link is stable, then the site's own harness pick, which the CLI accepts and ignores. The CLI
// reads only the path after /r/ and the query, and a page's address is its link.
export function recipeQuery(data, sel) {
  const dm = data.decisionModels[sel.dm];
  const q = new URLSearchParams();
  if (sel.pack) q.set("style", sel.pack);
  if (dm) q.set("decision_model", dm.slug);
  if (sel.hw) q.set("hardware", sel.hw);
  if (data.recipe.version) q.set("v", data.recipe.version);
  if (sel.harness) q.set("harness", sel.harness);
  return q.toString();
}

export function recipeLink(origin, data, sel) {
  return `${origin}/r/${data.recipe.id}?${recipeQuery(data, sel)}`;
}

// The download a recipe page offers: its config with every default, as
// `vllm-sr recipe export <recipe>` writes it. One config serves every harness.
export function configFile(recipeId) {
  return `/configs/${recipeId}.yaml`;
}

// Where CI's matrix puts the config of one recipe, style, decision model and platform.
export function matrixPath({ recipe, pack, dmSlug, platform }) {
  return `${recipe}/${pack}/${dmSlug}/${platform}.yaml`;
}

export function shellQuote(s) {
  return `'${String(s).replace(/'/g, "'\\''")}'`;
}

export function vllmRecipeUrl(hfId, hwId) {
  return `${VLLM_RECIPES}/${hfId}${hwId && hwId !== "cpu" ? `?hardware=${encodeURIComponent(hwId)}` : ""}`;
}

// The pack's recommended models for each of the recipe's levels, first choice first.
export function recommendations(data, packId) {
  const pack = data.packs[packId];
  return data.levels
    .filter((l) => data.recipe.levels.includes(l.id))
    .map((level) => ({
      level,
      models: (pack?.levels[level.id] || []).map((id) => ({ id, ...(pack.models[id] || { provider: null }) })),
    }));
}

// The decision models the docs size CPU routing for (vela3-fast takes 12 GiB) stay at or under
// this; where a page opens on a CPU host.
export const CPU_ROUTING_GIB = 16;
const GIB = 1024 ** 3 / 1e9;

// How a decision model fits where the selection runs it: within one GPU of the node (GiB against
// the node's GB), or in a CPU host's memory.
export function memoryFit(dm, hw) {
  const need = dm?.memoryGib || null;
  if (!hw) return { ok: true, need };
  if (hw.platform === "cpu") return { ok: true, need, cpu: true };
  return { ok: !need || need * GIB <= hw.perGpuGb, need, perGpuGb: hw.perGpuGb, gpu: hw.displayName };
}

export function fitNote(dm, hw) {
  const fit = memoryFit(dm, hw);
  if (!fit.need) return null;
  if (fit.cpu) return `Needs ${fit.need} GiB of memory on the CPU host.`;
  return fit.ok
    ? `Needs ${fit.need} GiB; fits on one ${fit.gpu} GPU (${fit.perGpuGb} GB).`
    : `Needs ${fit.need} GiB, more than one ${fit.gpu} GPU has (${fit.perGpuGb} GB).`;
}

// Unverified builds are selectable. Missing builds and models too large for one GPU aren't.
export function eligibleDecisionModels(data, hwId) {
  const hw = data.hardware[hwId];
  return Object.values(data.decisionModels).filter((m) => hw && runsOn(m, hw));
}

// Prefer the platform default, then the recipe default, then a verified model.
// Keep the CPU sizing preference separate from actual eligibility.
export function decisionModelFor(data, hwId, requested) {
  const platform = data.hardware[hwId]?.platform;
  const models = eligibleDecisionModels(data, hwId);
  if (models.some((m) => m.id === requested)) return requested;
  const sized = (m) => platform !== "cpu" || (m.memoryGib || 0) <= CPU_ROUTING_GIB;
  const find = (id) => models.find((m) => m.id === id || m.slug === id);
  const defaults = data.recipe.decisionModelDefaults || {};
  const byPlatform = [defaults[platform], defaults[platform === "cpu" ? "cpu" : "gpu"]].map(find).find(Boolean);
  if (byPlatform) return byPlatform.id;
  const general = find(data.recipe.defaultDecisionModel);
  if (general && sized(general)) return general.id;
  const ranked = (pool) => [...pool].sort((a, b) => (b.memoryGib || 0) - (a.memoryGib || 0))[0];
  const pick = ranked(models.filter((m) => sized(m) && m.platforms?.[platform] === "verified")) || ranked(models.filter(sized))
    || ranked(models);
  return pick?.id ?? null;
}

// A request to the Router once its models are bound, on the recipe's own model name, with one of
// the recipe's example prompts.
export function routerCurl(data, baseUrl = `http://localhost:${ROUTER_PORT}`) {
  const content = data.recipe.examplePrompt || "Plan the next step of this task.";
  const body = JSON.stringify({ model: data.recipe.entrypoint, messages: [{ role: "user", content }] });
  return `curl -s ${baseUrl}/v1/chat/completions \\\n  -H 'content-type: application/json' \\\n  -d ${shellQuote(body)}`;
}

function fill(template, values) {
  return String(template || "").replace(/\{(\w+)\}/g, (m, k) => (k in values ? values[k] : m));
}

export function harnessVerified(data, style, harness) {
  return data.connect ? data.connect[style]?.[harness] === true : null;
}

export function connectStep(data, sel, { baseUrl }) {
  const h = data.harnesses[sel.harness];
  if (!h) return null;
  const values = { base_url: baseUrl, model: data.recipe.entrypoint, api_key_env: "VLLM_SR_API_KEY" };
  const verified = harnessVerified(data, sel.pack, sel.harness);
  const support = { harness: h.id, title: h.title, level: h.level, done: h.done, applicable: h.applicable };
  if (h.connect) {
    return {
      tier: "command",
      verified,
      support,
      title: `Connect ${h.title}`,
      summary: `Points ${h.title} at the Router and checks it end to end, once every decision has a model that answers.`,
      code: [h.connect.command, h.connect.then].filter(Boolean).join("\n"),
      undo: h.connect.undo || null,
      launch: h.connect.launch || null,
      verifiedWith: h.verifiedWith || [],
      docs: h.docs,
    };
  }
  return {
    tier: "manual",
    verified,
    support,
    title: `Point ${h.title} at the Router`,
    summary: `No vllm-sr connect for ${h.title} yet: set it by hand once every decision has a model.`,
    steps: (h.manual?.steps || []).map((s) => fill(s, values)),
    file: h.manual?.file ? { ...h.manual.file, content: fill(h.manual.file.content, values) } : null,
    settings: { baseUrl, model: data.recipe.entrypoint },
    docs: h.docs,
  };
}

export function routerSteps(data, sel, origin = SITE_URL) {
  if (!sel.dm) return null;
  const link = recipeLink(origin, data, sel);
  const recs = recommendations(data, sel.pack);
  const pack = data.packs[sel.pack];
  const connectTo = (baseUrl) => {
    const step = connectStep(data, sel, { baseUrl });
    return step ? [{ id: "connect", ...step }] : [];
  };
  const ask = (baseUrl) => ({
    id: "ask",
    title: "Ask it",
    summary: "On the recipe's own model name, once every decision has a model that answers.",
    code: routerCurl(data, baseUrl),
  });
  const docker = [
    {
      id: "install",
      title: "Install vllm-sr",
      summary: "It runs the Router, the decision model and the Dashboard in Docker or Podman.",
      code: installCommand("docker"),
      alternative: { label: "or with pip", code: INSTALL_PIP },
    },
    {
      id: "serve",
      title: `Start ${data.recipe.title}`,
      summary: "No credentials needed: the Router waits for this recipe's models and prints the Dashboard's address.",
      code: `vllm-sr serve --recipe ${shellQuote(link)}`,
      link,
    },
    {
      id: "dashboard",
      title: "Choose the models in the Dashboard",
      summary: `The Dashboard opens on this recipe's setup at http://localhost:${DASHBOARD_PORT}.`,
      checklist: [
        ["Connections", "Add each source of models once: Anthropic, OpenAI, a compatible gateway, or vLLM and Ollama on your machines. Credentials stay in your instance."],
        ["Models", `Each step starts with the ${pack?.title || "recommended"} models below. Keep them or pick others; each gets a real test call.`],
        ["Try routing", "Probes shows the decision and the step that sample prompts get, with no model calls."],
        ["Activate", "Once every decision has a model that answers."],
      ],
      recommendations: recs,
    },
    ...connectTo(`http://localhost:${ROUTER_PORT}/v1`),
    ask(`http://localhost:${ROUTER_PORT}`),
  ];
  const kubernetes = [
    { ...docker[0], summary: "It writes the recipe's config and deploys it with Helm.", code: installCommand("kubernetes") },
    {
      id: "export",
      title: "Export the recipe's config",
      summary: "Each provider comes with a placeholder: fill it with a secret reference, never a key.",
      code: `vllm-sr recipe export ${shellQuote(link)} --output config.yaml`,
      link,
    },
    {
      id: "deploy",
      title: "Deploy it",
      summary: "On Kubernetes the models are bound in the file; there's no setup mode.",
      code: "vllm-sr config validate --config config.yaml\nvllm-sr serve --target kubernetes --config config.yaml --namespace vllm-sr",
      recommendations: recs,
    },
    ...connectTo(`http://<router-address>:${ROUTER_PORT}/v1`),
    ask(`http://<router-address>:${ROUTER_PORT}`),
  ];
  return { link, docker, kubernetes };
}
