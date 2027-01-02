// Reads recipes/ (the parent of this site, or RECIPES_ROOT) into the shape the pages render,
// at build time only: in Next's server components and in the scripts under scripts/.
// The layer schemas are recipes/SCHEMA.md's.
import fs from "node:fs";
import path from "node:path";
import yaml from "js-yaml";
import { parseChangelog, summaryOf } from "./markdown-meta.js";
import { withFormat } from "./formats.js";
import { contractOf, harnessOrder, supportOf } from "./support.js";

export function recipesRoot() {
  return path.resolve(process.env.RECIPES_ROOT || path.join(process.cwd(), ".."));
}

const GENERATED = path.resolve(process.env.RECIPES_GENERATED || path.join(process.cwd(), "src/generated"));

// What recipes/tools/build.py index derives, written by scripts/prepare.mjs: the decision models'
// runtime facts, the question types each routing recipe asks, and each harness's level under the
// support contract.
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
    asks: Object.fromEntries((index.routing || []).map((r) => [r.id, r.asks])),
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
    newModels: t.new_models || [],
    routerHarnesses: t.router_harnesses || [],
    // decision-3 -> "Decision 3.x": the taxonomy's titles, else the id in words.
    families: Object.fromEntries((t.decision_model_families || []).map((f) => [f.id, f.title || f.id])),
    support: contractOf(t),
  };
}

function wordsOf(id) {
  return String(id || "").split("-").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
}

// What a user asked last in an example, in words; a picture is left out.
function lastTurn(messages) {
  const content = messages.filter((m) => m.role === "user").at(-1)?.content;
  return (Array.isArray(content) ? content.map((part) => part?.text || "").join(" ") : String(content || "")).trim();
}

// The recipe's example prompts per decision (each probe's variants, on the decision it expects),
// the first one's words, and one short single-turn prompt to show in a request, a planning one first.
function examples(dir) {
  const counts = {};
  const turns = {};
  const short = [];
  for (const probe of readYaml(path.join(dir, "probes.yaml")).decisions || []) {
    const name = probe.expected_decision || probe.id;
    counts[name] = (counts[name] || 0) + Math.max(list(probe.variants).length, 1);
    for (const v of list(probe.variants)) {
      const msgs = list(v.messages);
      turns[name] ||= lastTurn(msgs);
      if (msgs.length === 1 && msgs[0].role === "user" && typeof msgs[0].content === "string" && msgs[0].content.length <= 140 && !v.agent) {
        short.push({ name, text: msgs[0].content });
      }
    }
  }
  const pick = short.find((s) => /^plan/.test(s.name)) || short[0];
  return { counts, turns, prompt: pick?.text || null };
}

function routingRecipe(dir, root, asks) {
  const r = readYaml(path.join(dir, "recipe.yaml"));
  const readme = readText(path.join(dir, "README.md"));
  const packs = r.packs || {};
  const supported = packs.supported || [];
  const dm = r.decision_model || {};
  const policy = r.recipe || {};
  const { counts: prompts, turns, prompt } = examples(dir);
  return {
    id: r.id || path.basename(dir),
    // The ids this recipe had before; their pages and links redirect here.
    aliases: list(r.previous_ids).map(String),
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
    // default: one model id, or one per platform (cpu, gpu); the CPU one is where a page opens, as
    // `serve --recipe` starts. Every model that answers what the recipe asks can run it.
    decisionModel: {
      default: typeof dm.default === "object" && dm.default ? dm.default.cpu || dm.default.gpu || Object.values(dm.default)[0] : dm.default || null,
      defaults: typeof dm.default === "object" && dm.default ? dm.default : null,
      asks: asks[r.id] || [],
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
    turns,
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
    // The ids this style had before; links naming them open it.
    aliases: list(p.previous_ids).map(String),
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

// The provider block of decision-models/<provider>/<model>.yaml.
function providerOf(r, file) {
  const p = r.provider || {};
  const name = p.name || r.meta?.provider || path.basename(path.dirname(file));
  const id = p.id || path.basename(path.dirname(file));
  const logo = p.logo || null;
  // A logo is a link, or a file in the repository that scripts/prepare.mjs copies into public/providers/.
  const logoUrl = logo ? (/^https?:\/\//.test(logo) ? logo : `/providers/${id}${path.extname(logo)}`) : null;
  return { id, name, logo, logoUrl, homepage: p.homepage || null };
}

// Where scripts and pages find a new model's picture; without one its card is plain.
const COVERS = path.join(process.cwd(), "public/covers");

// A model's formats, its own first: each with the id that serves it, the memory it needs and its own
// revision, both from the runtime catalog. A platform counts as verified for a format when the runtime
// has reference answers for it there, and a piece of hardware when a record of a run on it names the format.
function formatsOf(r, facts, taxonomy) {
  const classes = Object.fromEntries(taxonomy.platforms.map((p) => [p.id, p.servePlatform]));
  return Object.entries(r.variants || {}).map(([name, v]) => {
    const own = facts.variants?.[name] || {};
    const answered = own.reference_device_classes || [];
    return {
      id: v.precision,
      label: v.precision.toUpperCase(),
      modelId: v.model_id || r.model?.model_id,
      memoryGib: own.device_memory_gib || null,
      revision: own.revision ? String(own.revision).slice(0, 12) : null,
      platforms: Object.fromEntries(Object.entries(r.meta?.hardware || {}).map(([p, state]) => [p, state === "verified" && !answered.includes(classes[p]) ? "unverified" : state])),
      testedOn: own.tested_on || [],
    };
  });
}

function decisionModel(file, root, generated, taxonomy) {
  const r = readYaml(file);
  const meta = r.meta || {};
  const model = r.model || {};
  const facts = generated[meta.slug] || {};
  const family = model.family || r.family || path.basename(path.dirname(file));
  const slug = meta.slug || path.basename(file).replace(/\.ya?ml$/, "");
  const formats = formatsOf(r, facts, taxonomy);
  return {
    ...withFormat({ formats }),
    formats,
    // Keep the guide off the cards and the managed Engine's hardware and replica selectors.
    tensorParallel: Object.fromEntries(Object.values(r.variants || {})
      .filter((v) => v.tensor_parallel).map((v) => [v.precision, v.tensor_parallel])),
    slug,
    isNew: taxonomy.newModels.includes(slug),
    tagline: meta.tagline || null,
    size: meta.size || null,
    cover: fs.existsSync(path.join(COVERS, `${slug}.webp`)) ? `/covers/${slug}.webp` : null,
    provider: providerOf(r, file),
    family,
    familyTitle: taxonomy.families[family] || wordsOf(family),
    title: meta.title || meta.slug,
    description: meta.description || "",
    dateUpdated: meta.date_updated ? String(meta.date_updated) : null,
    install: model.install || {},
    serving: Object.fromEntries(Object.entries(r.serving || {}).map(([platform, s]) => [platform, {
      args: s.args || [],
      device: s.device || null,
      validatedOn: s.validated_on || [],
      replicasFlag: s.replicas ? s.replicas.flag || "-dp" : null,
    }])),
    parameters: formatParameters(facts.parameters),
    parameterCount: typeof facts.parameters === "number" ? facts.parameters : null,
    questionTypes: facts.question_types || [],
    // What it answers on the System One API besides: no routing rule asks these.
    apiQuestionTypes: facts.api_question_types || [],
    modalities: facts.modalities || [],
    spans: Array.isArray(facts.spans) ? facts.spans.length > 0 : typeof facts.spans === "boolean" ? facts.spans : null,
    source: rel(root, file),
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

// The new models first, in the taxonomy's order, then the others by name: the order of every list of
// models on the site, and so of their families.
function newFirst(decisionModels, newModels) {
  const place = (dm) => (dm.isNew ? newModels.indexOf(dm.slug) : newModels.length);
  return [...decisionModels].sort((a, b) => place(a) - place(b));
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
  const decisionModels = newFirst(yamlFiles(path.join(root, "decision-models")).map((f) => decisionModel(f, root, generated.facts, taxonomy)), taxonomy.newModels);
  cached = {
    root,
    taxonomy,
    recipes: subdirs(path.join(root, "routing"), "recipe.yaml").map((d) => routingRecipe(d, root, generated.asks)),
    packs: yamlFiles(path.join(root, "packs")).map((f) => pack(f, root)),
    decisionModels,
    providers: providersOf(decisionModels),
    harnesses: listedHarnesses(root, taxonomy, generated.levels),
    connect: connectMatrix(),
    setups: readJson(SETUPS_FILE, {}),
  };
  return cached;
}

export function byId(list, id) {
  return list.find((x) => x.id === id) || null;
}

// Whether a decision model answers every question type a routing recipe asks.
export function answers(dm, questionTypes) {
  return questionTypes.every((t) => dm.questionTypes.includes(t));
}
