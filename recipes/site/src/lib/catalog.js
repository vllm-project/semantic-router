// What the catalogs, the home page and the search need, taken from the loaded content at build time.
import { byId } from "./content.js";
import { hardwareState } from "./hardware.js";
import { modelLogo, modelTitle } from "./logos.js";

// The home page's featured recipes, in this order, when the tree has them.
const FEATURED = ["software-engineering", "private-assistant", "research"];

function categoryTitles(content) {
  return Object.fromEntries(content.taxonomy.categories.map((c) => [c.id, c.title]));
}

// The distinct model marks a style recommends across a recipe's levels, strongest level first.
function styleMarks(content, recipe, packId) {
  const pack = byId(content.packs, packId);
  if (!pack) return [];
  const marks = [];
  for (const level of [...recipe.levels].reverse()) {
    for (const id of pack.levels[level] || []) {
      const logo = modelLogo(id);
      if (logo && !marks.includes(logo)) marks.push(logo);
    }
  }
  return marks;
}

function connectAll(content, recipeId) {
  const cells = Object.values(content.connect?.[recipeId] || {}).flatMap((byHarness) => Object.values(byHarness));
  return cells.length > 0 && cells.every(Boolean);
}

export function recipeCards(content) {
  const titles = categoryTitles(content);
  return content.recipes.map((r) => ({
    id: r.id,
    title: r.title,
    summary: r.summary,
    category: r.category,
    categoryTitle: titles[r.category] || r.category,
    version: r.version,
    levels: r.levels.length,
    decisions: r.decisions.length,
    defaultPack: byId(content.packs, r.packs.default)?.title || r.packs.default,
    marks: styleMarks(content, r, r.packs.default),
    connectVerified: connectAll(content, r.id),
  }));
}

export function featuredRecipes(content) {
  const cards = recipeCards(content);
  return FEATURED.map((id) => cards.find((c) => c.id === id)).filter(Boolean);
}

// The taxonomy's categories that have recipes, each with its recipes.
export function categoryGroups(content) {
  const cards = recipeCards(content);
  return content.taxonomy.categories
    .map((c) => ({ ...c, recipes: cards.filter((r) => r.category === c.id) }))
    .filter((c) => c.recipes.length);
}

// Every recipe works with every listed harness, one command or manual settings.
export function worksWith(content) {
  return content.harnesses.map((h) => ({ id: h.id, title: h.title, oneCommand: !!h.connect, level: h.support.level }));
}

// The support matrix: the contract's layers, each check with every listed harness's status.
export function supportMatrix(content) {
  const { layers, checks } = content.taxonomy.support;
  return {
    harnesses: content.harnesses.map((h) => ({
      id: h.id, title: h.title, vendor: h.vendor, protocol: h.protocol,
      level: h.support.level, done: h.support.done, applicable: h.support.applicable,
    })),
    layers: layers.map((layer) => ({
      ...layer,
      checks: checks.filter((c) => c.layer === layer.id).map((c) => ({
        ...c,
        cells: content.harnesses.map((h) => {
          const s = h.support.checks.find((x) => x.id === c.id);
          return { harness: h.id, status: s.status, note: s.note };
        }),
      })),
    })).filter((layer) => layer.checks.length > 0),
  };
}

const MODALITY_ORDER = ["text", "image", "video"];

// The memory a model needs, from its smallest format to its largest: "12–24 GiB", or "32 GiB" with one.
function memoryOf(formats) {
  const gib = formats.map((f) => f.memoryGib).filter(Boolean).sort((a, b) => a - b);
  if (!gib.length) return null;
  return `${gib[0] === gib.at(-1) ? gib[0] : `${gib[0]}–${gib.at(-1)}`} GiB`;
}

export function engineCatalog(content) {
  const models = content.decisionModels.map((dm) => ({
    id: dm.id,
    slug: dm.slug,
    title: dm.title,
    family: dm.family,
    familyTitle: dm.familyTitle,
    provider: dm.provider,
    isNew: dm.isNew,
    tagline: dm.tagline,
    size: dm.size,
    cover: dm.cover,
    formats: dm.formats.map((f) => ({ id: f.id, label: f.label, modelId: f.modelId })),
    description: dm.description,
    parameters: dm.parameters,
    parameterCount: dm.parameterCount,
    memory: memoryOf(dm.formats),
    platforms: dm.platforms,
    // Per platform, the first hardware it's verified on.
    verifiedOn: Object.fromEntries(content.taxonomy.platforms.map((p) => [p.id, Object.values(content.taxonomy.hardware)
      .find((h) => h.platform === p.id && hardwareState(dm, h).state === "verified")?.id || null])),
    modalities: dm.modalities,
    spans: dm.spans,
  }));
  return {
    models,
    providers: content.providers,
    platforms: content.taxonomy.platforms.map((p) => ({ id: p.id, title: p.title })),
    families: content.providers.flatMap((p) => p.families),
    modalities: MODALITY_ORDER.filter((m) => models.some((x) => x.modalities.includes(m))),
  };
}

// Engine mode's sidebar: providers, their families, and each family's models, the new ones first, then smallest first.
export function modelTree(content) {
  return content.providers.map((p) => {
    const mine = content.decisionModels.filter((dm) => dm.provider.id === p.id);
    return {
      ...p,
      models: mine.map((dm) => ({ slug: dm.slug })),
      families: p.families.map((f) => ({
        ...f,
        models: mine.filter((dm) => dm.family === f.id)
          .sort((a, b) => (b.isNew ? 1 : 0) - (a.isNew ? 1 : 0) || (a.parameterCount || 0) - (b.parameterCount || 0))
          .map((dm) => ({ slug: dm.slug, parameters: dm.parameters, isNew: dm.isNew })),
      })),
    };
  });
}

// The Engine side of the home animation: the kinds of answer a decision model gives. The values are
// illustrative and carry no probability, so none reads as a model's result.
const ENGINE_ANSWERS = [
  { kind: "label", serves: (dm) => dm.questionTypes.includes("choice"), text: "Which team?", value: "team: support", short: "support" },
  { kind: "yes/no", serves: (dm) => dm.questionTypes.includes("noul"), text: "Is it urgent?", value: "urgent: yes", short: "yes" },
  { kind: "span", serves: (dm) => !!dm.spans, text: "Who wrote it?", value: "email: jane@…", short: "email" },
];

// The home animation's content, from the data: the levels and their first recommended model in
// the featured recipe's default style, where its decisions start, and the kinds of answer its CPU
// default decision model gives in Engine mode.
export function modeAnimation(content) {
  const recipe = byId(content.recipes, FEATURED[0]) || content.recipes[0];
  if (!recipe) return null;
  const setup = content.setups[recipe.id]?.[recipe.packs.default];
  const pack = byId(content.packs, recipe.packs.default);
  const titles = Object.fromEntries(content.taxonomy.levels.map((l) => [l.id, l.title]));
  const levels = ["max", "strong", "general", "fast"].filter((id) => recipe.levels.includes(id)).map((id) => {
    const modelId = pack?.levels[id]?.[0];
    const name = modelTitle(modelId, pack?.models[modelId]?.hfId).replace(/^Claude /, "");
    return { id, title: titles[id] || id, model: modelId ? { title: name, logo: modelLogo(modelId) } : null };
  });
  const startOf = (name) => setup?.decisions.find((d) => d.name === name)?.steps?.[0] || null;
  // A wrong answer moves one step up the ladder from where implementation started.
  const implement = startOf("implement");
  const at = recipe.ladder.findIndex((s) => s.model.split(".")[0] === implement?.level && (s.effort || null) === (implement?.effort || null));
  const up = recipe.ladder[Math.min(at + 1, recipe.ladder.length - 1)]?.model.split(".")[0];
  const turns = [
    { text: "Plan the cache layer", short: "Plan the cache", reading: "plan · hard", level: startOf("plan-hard")?.level },
    { text: "Now write the tests", short: "Write the tests", reading: "work", level: implement?.level },
    { text: "That's wrong", short: "That's wrong", reading: "wrong answer", level: at >= 0 ? up : null },
    { text: "Quick: grep -i?", short: "Quick question", reading: "ask", level: startOf("quick")?.level },
  ].filter((t) => t.level && levels.some((l) => l.id === t.level));

  // The CPU default, as `vllm-sr serve` starts it, and only the kinds of answer it gives.
  const dm = byId(content.decisionModels, recipe.decisionModel.defaults?.cpu || recipe.decisionModel.default);
  const requests = dm ? ENGINE_ANSWERS.filter((a) => a.serves(dm)).map(({ serves, ...a }) => ({ ...a, model: dm.id })) : [];
  return { levels, turns, engine: { requests } };
}

// The header search: recipes, decision models and harnesses.
export function searchIndex(content) {
  const titles = categoryTitles(content);
  return [
    ...content.recipes.map((r) => ({
      type: "recipe", id: r.id, title: r.title, detail: `Routing recipe · ${titles[r.category] || r.category}`, href: `/r/${r.id}/`,
      icon: r.id, terms: [r.summary, ...r.tags, ...r.aliases, r.category].join(" "),
    })),
    ...content.decisionModels.map((dm) => ({
      type: "model", id: dm.id, title: dm.id, isNew: dm.isNew, formats: dm.formats.map((f) => ({ id: f.id, modelId: f.modelId })), detail: `Decision model · ${[dm.parameters, dm.provider.name].filter(Boolean).join(" · ")}`, href: `/e/${dm.slug}/`,
      providerLogo: dm.provider.logoUrl, terms: [dm.title, dm.description, dm.family, dm.provider.name, ...dm.modalities, ...dm.formats.map((f) => f.id)].join(" "),
    })),
    ...content.harnesses.map((h) => ({
      type: "harness", id: h.id, title: h.title, detail: `Harness · ${h.support.level === "supported" ? "Supported" : "Preview"}`, href: `/harnesses/${h.id}/`,
      logo: h.id, terms: [h.protocol, h.connect ? "connect" : "manual"].filter(Boolean).join(" "),
    })),
  ];
}
