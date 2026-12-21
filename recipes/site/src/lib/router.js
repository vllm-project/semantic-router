// Router mode: the recipe link the CLI takes, and the steps a recipe page shows for one
// selection. Pure, so the static HTML and the client render the same text.

export const SITE_URL = "https://recipes.vllm-sr.ai";
export const ROUTER_PORT = 8899;
export const DASHBOARD_PORT = 8700;
export const INSTALL = "curl -fsSL https://vllm-sr.ai/install.sh | bash -s -- --channel dev";
export const INSTALL_PIP = "python3 -m venv .venv && source .venv/bin/activate\npython -m pip install --upgrade --pre vllm-sr";
export const VLLM_RECIPES = "https://recipes.vllm.ai";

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
// this; a bigger one runs on a CPU host but is flagged.
export const CPU_ROUTING_GIB = 16;
const GIB = 1024 ** 3 / 1e9;

// How a decision model fits where the selection runs it: within one GPU of the node (GiB against
// the node's GB), which it must, or on a CPU host, where a large model is flagged.
export function memoryFit(dm, hw) {
  const need = dm?.memoryGib || null;
  if (!hw) return { ok: true, need };
  if (hw.platform === "cpu") return { ok: true, need, cpu: true, warn: !!need && need > CPU_ROUTING_GIB };
  return { ok: !need || need * GIB <= hw.perGpuGb, need, perGpuGb: hw.perGpuGb, gpu: hw.displayName };
}

export function fitNote(dm, hw) {
  const fit = memoryFit(dm, hw);
  if (!fit.need) return null;
  if (fit.cpu) {
    return fit.warn
      ? `Needs ${fit.need} GiB of memory on the CPU host; on a CPU, a model of ${CPU_ROUTING_GIB} GiB or less suits routing.`
      : `Needs ${fit.need} GiB of memory on the CPU host.`;
  }
  return fit.ok
    ? `Needs ${fit.need} GiB; fits on one ${fit.gpu} GPU (${fit.perGpuGb} GB).`
    : `Needs ${fit.need} GiB, more than one ${fit.gpu} GPU has (${fit.perGpuGb} GB).`;
}

// The decision model a selection moves to when its hardware changes: the recipe's default for that
// platform, else its default, else the largest validated model that fits and is verified there,
// else any that fits.
export function decisionModelFor(data, hwId) {
  const hw = data.hardware[hwId];
  const platform = hw?.platform || "cpu";
  const models = Object.values(data.decisionModels);
  const fits = (m) => memoryFit(m, hw).ok && !memoryFit(m, hw).warn;
  const byDefault = [data.recipe.decisionModelDefaults?.[platform], data.recipe.decisionModelDefaults?.[platform === "cpu" ? "cpu" : "gpu"], data.recipe.defaultDecisionModel]
    .map((id) => models.find((m) => m.id === id || m.slug === id))
    .find((m) => m && fits(m));
  if (byDefault) return byDefault.id;
  const ranked = (pool) => [...pool].sort((a, b) => (b.memoryGib || 0) - (a.memoryGib || 0))[0];
  const validated = models.filter((m) => m.validated !== false && fits(m));
  const pick = ranked(validated.filter((m) => m.platforms?.[platform] === "verified")) || ranked(validated)
    || ranked(models.filter((m) => fits(m) && m.platforms?.[platform] === "verified")) || ranked(models.filter(fits));
  return pick?.id || models[0]?.id;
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
      summary: `Once every decision has a model that answers, this points ${h.title} at the Router and checks it end to end. Until then it says what's missing.`,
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
    summary: `${h.title} has no vllm-sr connect yet; set it up by hand once every decision has a model.`,
    steps: (h.manual?.steps || []).map((s) => fill(s, values)),
    file: h.manual?.file ? { ...h.manual.file, content: fill(h.manual.file.content, values) } : null,
    settings: { baseUrl, model: data.recipe.entrypoint },
    docs: h.docs,
  };
}

export function routerSteps(data, sel, origin = SITE_URL) {
  const link = recipeLink(origin, data, sel);
  const recs = recommendations(data, sel.pack);
  const pack = data.packs[sel.pack];
  const connectTo = (baseUrl) => {
    const step = connectStep(data, sel, { baseUrl });
    return step ? [{ id: "connect", ...step }] : [];
  };
  const docker = [
    {
      id: "install",
      title: "Install vllm-sr",
      summary: "The CLI runs the Router, its decision model and the Dashboard in Docker or Podman.",
      code: INSTALL,
      alternative: { label: "or with pip", code: INSTALL_PIP },
    },
    {
      id: "serve",
      title: `Start ${data.recipe.title}`,
      summary: "It starts the Router, the decision model and the Dashboard, with no credentials yet. The Router waits for this recipe's models, says what's missing, and prints the Dashboard's address.",
      code: `vllm-sr serve --recipe ${shellQuote(link)}`,
      curl: routerCurl(data),
      link,
    },
    {
      id: "dashboard",
      title: "Choose the models in the Dashboard",
      summary: `The Dashboard opens on this recipe's setup at http://localhost:${DASHBOARD_PORT}.`,
      checklist: [
        "Connections: add each source of models once: Anthropic, OpenAI, an OpenAI-compatible gateway, or vLLM and Ollama on your own machines. Credentials stay in your instance.",
        `Models for each decision: every step starts with the ${pack?.title || "recommended"} models below. Keep them or pick others from your connections; each choice gets a real test call.`,
        "Try routing first: Probes shows which decision and step sample prompts get, and why, with no model calls.",
        "Activate once every decision has a model that answers. Steps you leave unbound are skipped.",
      ],
      recommendations: recs,
    },
    ...connectTo(`http://localhost:${ROUTER_PORT}/v1`),
  ];
  const kubernetes = [
    { ...docker[0], summary: "The CLI writes the recipe's config and deploys it with Helm." },
    {
      id: "export",
      title: "Export the recipe's config",
      summary: "The config lists each provider with a placeholder; fill them with secret references, never keys.",
      code: `vllm-sr recipe export ${shellQuote(link)} --output config.yaml`,
      link,
    },
    {
      id: "deploy",
      title: "Deploy it",
      summary: "Setup mode isn't available on Kubernetes, so the models are bound in the file.",
      code: "vllm-sr config validate --config config.yaml\nvllm-sr serve --target kubernetes --config config.yaml --namespace vllm-sr",
      curl: routerCurl(data, `http://<router-address>:${ROUTER_PORT}`),
      recommendations: recs,
    },
    ...connectTo(`http://<router-address>:${ROUTER_PORT}/v1`),
  ];
  return { link, docker, kubernetes };
}
