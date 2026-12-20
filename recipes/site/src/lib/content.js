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

// What recipes/tools/build.py index derives, written by scripts/prepare.mjs: the decision models'
// runtime facts and each harness's level under the support contract.
export const INDEX_FILE = path.resolve(process.env.RECIPES_INDEX || path.join(process.cwd(), "src/generated/index.json"));

function generatedIndex() {
  const index = fs.existsSync(INDEX_FILE) ? JSON.parse(fs.readFileSync(INDEX_FILE, "utf8")) : {};
  return {
    facts: Object.fromEntries((index.decision_models || []).map((dm) => [dm.meta?.slug, dm.facts])),
    levels: Object.fromEntries((index.harnesses || []).map((h) => [h.id, h.level])),
  };
}

// connect's Router check per recipe, style and harness (recipes/tools/connect_matrix.py --json).
export const MATRIX_FILE = path.resolve(process.env.RECIPES_CONNECT_MATRIX || path.join(process.cwd(), "src/generated/connect-matrix.json"));

function connectMatrix() {
  if (!fs.existsSync(MATRIX_FILE)) return null;
  const out = {};
  for (const cell of JSON.parse(fs.readFileSync(MATRIX_FILE, "utf8"))) {
    ((out[cell.recipe] ||= {})[cell.style] ||= {})[cell.harness] = cell.findings.length === 0;
  }
  return out;
}

function readYaml(file) {
  return yaml.load(fs.readFileSync(file, "utf8")) ?? {};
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
    support: contractOf(t),
  };
}

function routingRecipe(dir, root) {
  const r = readYaml(path.join(dir, "recipe.yaml"));
  const readme = readText(path.join(dir, "README.md"));
  const packs = r.packs || {};
  const supported = packs.supported || [];
  const dm = r.decision_model || {};
  return {
    id: r.id || path.basename(dir),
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
    // recipe's probes pass, which is what the site offers when it's recorded.
    decisionModel: {
      default: typeof dm.default === "object" && dm.default ? dm.default.gpu || dm.default.cpu || Object.values(dm.default)[0] : dm.default || null,
      defaults: typeof dm.default === "object" && dm.default ? dm.default : dm.defaults || null,
      supported: dm.validated || dm.supported || [],
      judgment: dm.judgment || null,
    },
    category: r.category || null,
    ladder: (r.ladder || []).map((s) => ({ model: s.model, effort: s.effort || null, failover: s.failover || [] })),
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
    source: rel(root, file),
  };
}

function decisionModel(file, root, generated) {
  const r = readYaml(file);
  const meta = r.meta || {};
  const model = r.model || {};
  const facts = generated[meta.slug] || {};
  return {
    id: model.model_id || `vllm-sr/${meta.slug}`,
    slug: meta.slug || path.basename(file).replace(/\.ya?ml$/, ""),
    family: model.family || path.basename(path.dirname(file)),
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
    memoryGib: facts.device_memory_gib || r.variants?.default?.vram_minimum_gb || null,
    questionTypes: facts.question_types || [],
    modalities: facts.modalities || [],
    spans: Array.isArray(facts.spans) ? facts.spans.length > 0 : typeof facts.spans === "boolean" ? facts.spans : null,
    revision: facts.revision ? String(facts.revision).slice(0, 12) : null,
    records: r.records || [],
    source: rel(root, file),
  };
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

let cached = null;

export function loadContent(root = recipesRoot()) {
  if (cached && cached.root === root) return cached;
  const generated = generatedIndex();
  const taxonomy = taxonomyOf(readYaml(path.join(root, "taxonomy.yaml")));
  cached = {
    root,
    taxonomy,
    recipes: subdirs(path.join(root, "routing"), "recipe.yaml").map((d) => routingRecipe(d, root)),
    packs: yamlFiles(path.join(root, "packs")).map((f) => pack(f, root)),
    decisionModels: yamlFiles(path.join(root, "decision-models")).map((f) => decisionModel(f, root, generated.facts)),
    judgments: subdirs(path.join(root, "judgments"), "judgment.yaml").map((d) => judgment(d, root)),
    harnesses: listedHarnesses(root, taxonomy, generated.levels),
    connect: connectMatrix(),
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
