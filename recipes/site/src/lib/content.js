// Reads recipes/ (the parent of this site, or RECIPES_ROOT) into the shape the pages render,
// at build time only: in Next's server components and in the scripts under scripts/.
// The layer schemas are recipes/SCHEMA.md's.
import fs from "node:fs";
import path from "node:path";
import yaml from "js-yaml";
import { parseChangelog, summaryOf } from "./markdown-meta.js";
import { contractOf, harnessOrder, supportOf } from "./support.js";

export function recipesRoot() {
  return path.resolve(process.env.RECIPES_ROOT || path.join(process.cwd(), ".."));
}

const GENERATED = path.resolve(process.env.RECIPES_GENERATED || path.join(process.cwd(), "src/generated"));

// What recipes/tools/build.py index derives, written by scripts/prepare.mjs: the decision models'
// runtime facts and each harness's level under the support contract.
export const INDEX_FILE = path.resolve(process.env.RECIPES_INDEX || path.join(GENERATED, "index.json"));
// compose.py's setup() for every recipe and style: each decision's binding and steps with the
// style's recommended models, as the Dashboard binds them.
export const SETUPS_FILE = path.join(GENERATED, "setups.json");

function readJson(file, fallback) {
  return fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : fallback;
}

function generatedIndex() {
  const index = readJson(INDEX_FILE, {});
  return {
    facts: Object.fromEntries((index.decision_models || []).map((dm) => [dm.meta?.slug, dm.facts])),
    levels: Object.fromEntries((index.harnesses || []).map((h) => [h.id, h.level])),
  };
}

// connect's Router check per recipe, style and harness (recipes/tools/connect_matrix.py --json).
export const MATRIX_FILE = path.resolve(process.env.RECIPES_CONNECT_MATRIX || path.join(GENERATED, "connect-matrix.json"));

function connectMatrix() {
  if (!fs.existsSync(MATRIX_FILE)) return null;
  const out = {};
  for (const cell of JSON.parse(fs.readFileSync(MATRIX_FILE, "utf8"))) {
    ((out[cell.recipe] ||= {})[cell.style] ||= {})[cell.harness] = cell.findings.length === 0;
  }
  return out;
}

function readYaml(file) {
  return fs.existsSync(file) ? yaml.load(fs.readFileSync(file, "utf8")) ?? {} : {};
}

function readText(file) {
  return fs.existsSync(file) ? fs.readFileSync(file, "utf8") : "";
}

function yamlFiles(dir) {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) return yamlFiles(full);
    return /\.ya?ml$/.test(entry.name) ? [full] : [];
  }).sort();
}

function subdirs(dir, file) {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir, { withFileTypes: true })
    .filter((d) => d.isDirectory() && fs.existsSync(path.join(dir, d.name, file)))
    .map((d) => path.join(dir, d.name))
    .sort();
}

const rel = (root, p) => path.relative(root, p).split(path.sep).join("/");
const list = (v) => (Array.isArray(v) ? v : v ? [v] : []);

// 26086635760 -> 26.1B, 8390000000 -> 8.39B, 595000000 -> 0.595B, as the docs' model pages print them.
export function formatParameters(n) {
  if (typeof n !== "number") return n || null;
  const b = n / 1e9;
  return `${b >= 10 ? b.toFixed(1) : b >= 1 ? b.toFixed(2) : b.toPrecision(3)}B`;
}

function taxonomyOf(t) {
  const platforms = (t.platforms || []).map((p) => ({
    id: p.id, title: p.title || p.id, servePlatform: p.serve_platform || p.id, device: p.device || null,
  }));
  const hardware = Object.fromEntries(Object.entries(t.hardware || {}).map(([id, h]) => [id, {
    id,
    brand: h.brand || "",
    displayName: h.display_name || id,
    description: h.description || "",
    gpuCount: h.gpu_count || 0,
    vramGb: h.vram_gb || 0,
    perGpuGb: h.gpu_count ? Math.round((h.vram_gb || 0) / h.gpu_count) : 0,
    platform: h.platform || (id === "cpu" ? "cpu" : null),
  }]));
  return {
    levels: (t.levels || []).map((l) => ({ id: l.id, title: l.title || l.label || l.id, description: l.description || "" })),
    scenarios: (t.scenarios || []).map((s) => ({ id: s.id, title: s.title || s.label || s.id })),
    categories: (t.categories || []).map((c) => ({ id: c.id, title: c.title || c.id })),
    deployments: (t.deployments || []).map((d) => ({ id: d.id, title: d.title || d.id })),
    platforms,
    hardware,
    questionTypes: t.question_types || [],
    modalities: t.modalities || [],
    routerHarnesses: t.router_harnesses || [],
    // decision-3 -> "Decision 3.x": the taxonomy's titles, else the id in words.
    families: Object.fromEntries((t.decision_model_families || []).map((f) => [f.id, f.title || f.id])),
    support: contractOf(t),
  };
}

function wordsOf(id) {
  return String(id || "").split("-").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
}

// The recipe's example prompts per decision (each probe's variants, on the decision it expects),
// and one short single-turn prompt to show in a request, a planning one first.
function examples(dir) {
  const counts = {};
  const short = [];
  for (const probe of readYaml(path.join(dir, "probes.yaml")).decisions || []) {
    const name = probe.expected_decision || probe.id;
    counts[name] = (counts[name] || 0) + Math.max(list(probe.variants).length, 1);
    for (const v of list(probe.variants)) {
      const msgs = list(v.messages);
      if (msgs.length === 1 && msgs[0].role === "user" && typeof msgs[0].content === "string" && msgs[0].content.length <= 140 && !v.agent) {
        short.push({ name, text: msgs[0].content });
      }
    }
  }
  const pick = short.find((s) => /^plan/.test(s.name)) || short[0];
  return { counts, prompt: pick?.text || null };
}

// A recipe's probe scores per decision model (routing/<id>/probe-scores.yaml's `scores`): passed of
// total with the run's platform, date and record, or why the model wasn't run. Keys are model ids
// (vllm-sr/<slug>) or slugs; "19/23" and a list of {model, passed, total} read too.
export function probeScores(raw) {
  const entries = Array.isArray(raw) ? raw.map((e) => [e.model || e.decision_model || e.id, e]) : Object.entries(raw || {});
  const out = {};
  for (const [key, value] of entries) {
    if (!key) continue;
    const v = typeof value === "string" ? { score: value } : value || {};
    const [p, t] = String(v.score || "").split("/").map(Number);
    const passed = v.passed ?? v.matched ?? v.pass ?? (Number.isFinite(p) ? p : null);
    const total = v.total ?? v.probes ?? v.of ?? (Number.isFinite(t) ? t : null);
    const id = String(key).includes("/") ? String(key) : `vllm-sr/${key}`;
    out[id] = {
      passed: typeof passed === "number" ? passed : null,
      total: typeof total === "number" ? total : null,
      date: v.date || v.run || v.recorded || v.run_date || null,
      platform: v.platform || null,
      record: v.record || null,
      notRun: v.not_run || null,
    };
  }
  return out;
}

function routingRecipe(dir, root) {
  const r = readYaml(path.join(dir, "recipe.yaml"));
  const readme = readText(path.join(dir, "README.md"));
  const packs = r.packs || {};
  const supported = packs.supported || [];
  const dm = r.decision_model || {};
  const policy = r.recipe || {};
  const { counts: prompts, prompt } = examples(dir);
  return {
    id: r.id || path.basename(dir),
    // The ids this recipe had before; their pages and links redirect here.
    aliases: [...list(r.aliases), ...list(r.previous_ids), ...list(r.renamed_from)].map(String),
    title: r.title || r.id,
    summary: r.summary || "",
    description: r.description || summaryOf(readme) || "",
    scenario: r.scenario || null,
    tags: r.tags || [],
    version: r.version ? String(r.version) : null,
    dateAdded: r.date_added ? String(r.date_added) : null,
    dateUpdated: r.date_updated ? String(r.date_updated) : null,
    entrypoint: r.entrypoint || `vllm-sr/${r.id}`,
    levels: r.levels || [],
    packs: { default: packs.default || supported[0] || null, supported },
    // default: one model id, or one per platform (cpu, gpu, amd, nvidia); validated: where the
    // recipe's probes pass, which the site offers first.
    decisionModel: {
      default: typeof dm.default === "object" && dm.default ? dm.default.gpu || dm.default.cpu || Object.values(dm.default)[0] : dm.default || null,
      defaults: typeof dm.default === "object" && dm.default ? dm.default : dm.defaults || null,
      supported: dm.validated || dm.supported || [],
      judgment: dm.judgment || null,
      scores: probeScores(readYaml(path.join(dir, "probe-scores.yaml")).scores || dm.probes || dm.scores || r.probe_scores),
    },
    category: r.category || null,
    ladder: (r.ladder || []).map((s) => ({ model: s.model, effort: s.effort || null, failover: s.failover || [] })),
    bindings: r.bindings || {},
    decisions: (policy.decisions || []).map((d) => ({
      name: d.name,
      description: d.description || "",
      rules: d.rules || null,
      move: d.retention?.move || null,
      prompts: prompts[d.name] || 0,
    })),
    signals: policy.signals || {},
    prompts: Object.values(prompts).reduce((n, c) => n + c, 0),
    examplePrompt: prompt,
    readme,
    changelog: parseChangelog(readText(path.join(dir, "CHANGELOG.md"))),
    source: rel(root, dir),
    files: ["recipe.yaml", "recipe.dsl", "probes.yaml", "README.md", "CHANGELOG.md"].filter((f) => fs.existsSync(path.join(dir, f))),
  };
}

function pack(file, root) {
  const p = readYaml(file);
  const models = Object.fromEntries(Object.entries(p.models || {}).map(([id, m]) => [id, {
    id,
    provider: m.provider,
    protocol: m.protocol || null,
    hfId: m.hf_id || null,
    port: m.port || null,
    serve: m.serve || null,
    local: !!m.local,
  }]));
  return {
    id: p.id || path.basename(file).replace(/\.ya?ml$/, ""),
    title: p.title || p.id,
    summary: p.summary || "",
    description: p.description || "",
    deployment: p.deployment || null,
    providers: Object.keys(p.providers || {}),
    models,
    levels: p.levels || {},
    pools: p.pools || {},
    source: rel(root, file),
  };
}

const slugOf = (s) => String(s || "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

// The provider block of decision-models/<provider>/<model>.yaml, else the provider named in
// meta, else the directory.
function providerOf(r, file) {
  const p = typeof r.provider === "object" && r.provider ? r.provider : {};
  const name = p.name || r.meta?.provider || path.basename(path.dirname(file));
  const id = p.id || slugOf(name);
  const logo = p.logo || null;
  // A logo is a link, or a file in the repository that scripts/prepare.mjs copies into public/providers/.
  const logoUrl = logo ? (/^https?:\/\//.test(logo) ? logo : `/providers/${id}${path.extname(logo)}`) : null;
  return { id, name, logo, logoUrl, homepage: p.homepage || null };
}

function decisionModel(file, root, generated, families) {
  const r = readYaml(file);
  const meta = r.meta || {};
  const model = r.model || {};
  const facts = generated[meta.slug] || {};
  const family = model.family || r.family || path.basename(path.dirname(file));
  return {
    id: model.model_id || `vllm-sr/${meta.slug}`,
    slug: meta.slug || path.basename(file).replace(/\.ya?ml$/, ""),
    provider: providerOf(r, file),
    family,
    familyTitle: families[family] || wordsOf(family),
    title: meta.title || meta.slug,
    description: meta.description || "",
    dateUpdated: meta.date_updated ? String(meta.date_updated) : null,
    platforms: meta.hardware || {},
    install: model.install || {},
    serving: Object.fromEntries(Object.entries(r.serving || {}).map(([platform, s]) => [platform, {
      args: s.args || [],
      device: s.device || null,
      validatedOn: s.validated_on || [],
      replicasFlag: s.replicas ? s.replicas.flag || "-dp" : null,
    }])),
    precision: r.variants?.default?.precision || null,
    parameters: formatParameters(facts.parameters),
    parameterCount: typeof facts.parameters === "number" ? facts.parameters : null,
    memoryGib: facts.device_memory_gib || r.variants?.default?.vram_minimum_gb || null,
    questionTypes: facts.question_types || [],
    modalities: facts.modalities || [],
    spans: Array.isArray(facts.spans) ? facts.spans.length > 0 : typeof facts.spans === "boolean" ? facts.spans : null,
    revision: facts.revision ? String(facts.revision).slice(0, 12) : null,
    records: (r.records || []).map((x) => (typeof x === "string" ? { source: x } : x)).filter((x) => x.source),
    // Where the runtime's recorded reference answers are listed: the model's docs page, Hardware.
    referencesUrl: referencesUrl(facts, providerOf(r, file).id, family, meta.slug),
    source: rel(root, file),
  };
}

// The docs' supported-model page lists the device classes a model's reference answers are
// recorded for (tools/docs/generate_model_pages.py writes it). Facts may name the page; vLLM-SR's
// own models follow the generator's paths.
function referencesUrl(facts, provider, family, slug) {
  if (facts.docs_page) return `https://vllm-sr.ai/docs/${facts.docs_page}#hardware`;
  if (provider !== "vllm-sr" || !slug) return null;
  return `https://vllm-sr.ai/docs/model-runtime/supported-models/${family}/${slug.replace(/\./g, "-")}#hardware`;
}

function judgment(dir, root) {
  const j = readYaml(path.join(dir, "judgment.yaml"));
  return {
    id: j.id || path.basename(dir),
    title: j.title || j.id,
    summary: j.summary || "",
    requires: {
      questionTypes: j.requires?.question_types || [],
      modalities: j.requires?.modalities || [],
      spans: !!j.requires?.spans,
    },
    request: j.request || {},
    sample: j.sample || null,
    readme: readText(path.join(dir, "README.md")),
    source: rel(root, dir),
  };
}

function harness(file, root, contract, levels) {
  const h = readYaml(file);
  const id = h.id || path.basename(file).replace(/\.ya?ml$/, "");
  return {
    id,
    routerId: h.router_id || null,
    title: h.title || h.id,
    vendor: h.vendor || null,
    homepage: h.homepage || null,
    protocol: h.protocol || null,
    identity: h.identity || "",
    connect: h.connect || null,
    manual: h.manual || null,
    docs: h.docs || null,
    verifiedWith: h.verified_with || [],
    support: supportOf(h.support, contract, levels[id]),
    source: rel(root, file),
  };
}

// The harnesses at Preview or above, in the taxonomy's order.
function listedHarnesses(root, taxonomy, levels) {
  return yamlFiles(path.join(root, "harnesses"))
    .map((f) => harness(f, root, taxonomy.support, levels))
    .filter((h) => h.support.level)
    .sort(harnessOrder(taxonomy.routerHarnesses));
}

// The providers of the decision models, each with how many it publishes, largest first.
function providersOf(decisionModels) {
  const byId = new Map();
  for (const dm of decisionModels) {
    const p = byId.get(dm.provider.id) || { ...dm.provider, models: 0, families: [] };
    p.models += 1;
    if (!p.families.some((f) => f.id === dm.family)) p.families.push({ id: dm.family, title: dm.familyTitle });
    byId.set(p.id, p);
  }
  return [...byId.values()].sort((a, b) => b.models - a.models || a.name.localeCompare(b.name));
}

let cached = null;

export function loadContent(root = recipesRoot()) {
  if (cached && cached.root === root) return cached;
  const generated = generatedIndex();
  const taxonomy = taxonomyOf(readYaml(path.join(root, "taxonomy.yaml")));
  const decisionModels = yamlFiles(path.join(root, "decision-models")).map((f) => decisionModel(f, root, generated.facts, taxonomy.families));
  cached = {
    root,
    taxonomy,
    recipes: subdirs(path.join(root, "routing"), "recipe.yaml").map((d) => routingRecipe(d, root)),
    packs: yamlFiles(path.join(root, "packs")).map((f) => pack(f, root)),
    decisionModels,
    providers: providersOf(decisionModels),
    judgments: subdirs(path.join(root, "judgments"), "judgment.yaml").map((d) => judgment(d, root)),
    harnesses: listedHarnesses(root, taxonomy, generated.levels),
    connect: connectMatrix(),
    setups: readJson(SETUPS_FILE, {}),
  };
  return cached;
}

export function byId(list, id) {
  return list.find((x) => x.id === id) || null;
}

// Whether a decision model answers what a judgment set asks: its question types, its
// modalities and, when the set needs them, spans.
export function answers(dm, judgmentSet) {
  if (!judgmentSet) return true;
  const req = judgmentSet.requires;
  return req.questionTypes.every((t) => dm.questionTypes.includes(t))
    && req.modalities.every((m) => dm.modalities.includes(m))
    && (!req.spans || dm.spans);
}
