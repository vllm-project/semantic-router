// What the catalogs, the home page and the search need, taken from the loaded content at build time.
import { answers, byId } from "./content.js";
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

export function engineCatalog(content) {
  const models = content.decisionModels.map((dm) => ({
    id: dm.id,
    slug: dm.slug,
    title: dm.title,
    family: dm.family,
    familyTitle: dm.familyTitle,
    provider: dm.provider,
    description: dm.description,
    parameters: dm.parameters,
    parameterCount: dm.parameterCount,
    memoryGib: dm.memoryGib,
    platforms: dm.platforms,
    questionTypes: dm.questionTypes,
    modalities: dm.modalities,
    spans: dm.spans,
    judgments: content.judgments.filter((j) => answers(dm, j)).map((j) => j.id),
  }));
  return {
    models,
    providers: content.providers,
    judgments: content.judgments.map((j) => ({
      id: j.id, title: j.title, summary: j.summary, requires: j.requires,
      models: models.filter((m) => m.judgments.includes(j.id)).length,
    })),
    platforms: content.taxonomy.platforms.map((p) => ({ id: p.id, title: p.title })),
    families: content.providers.flatMap((p) => p.families),
    modalities: MODALITY_ORDER.filter((m) => models.some((x) => x.modalities.includes(m))),
  };
}

// Engine mode's sidebar: providers, their families, and each family's models, smallest first.
export function modelTree(content) {
  return content.providers.map((p) => {
    const mine = content.decisionModels.filter((dm) => dm.provider.id === p.id);
    return {
      ...p,
      models: mine.map((dm) => ({ slug: dm.slug })),
      families: p.families.map((f) => ({
        ...f,
        models: mine.filter((dm) => dm.family === f.id)
          .sort((a, b) => (a.parameterCount || 0) - (b.parameterCount || 0))
          .map((dm) => ({ slug: dm.slug, parameters: dm.parameters })),
      })),
    };
  });
}

// The home animation's content, from the data: the levels and their first recommended model in
// the featured recipe's default style, where its decisions start, and judgment sets' recorded
// answers, each with the model that recorded it.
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

  // A label, a yes/no and a span, with the answers the recipe's own default decision models recorded,
  // so every name shown is a default's; without such a recording, the question asked, under the CPU default.
  const defaults = Object.values(recipe.decisionModel.defaults || {});
  const cpuDefault = recipe.decisionModel.defaults?.cpu || recipe.decisionModel.default;
  const sample = (id) => {
    const s = byId(content.judgments, id)?.sample || null;
    return s && defaults.includes(s.model) ? s : null;
  };
  const reading = sample("agent-turn-reading");
  const role = reading?.answers?.role;
  const p = role?.probabilities?.[role.choice]?.toFixed(2);
  const guard = sample("guardrails");
  // A noul answer is P(yes).
  const [question, yes] = Object.entries(guard?.answers || {}).find(([, a]) => a.type === "noul") || ["jailbreak", null];
  const answer = yes ? (yes.noul >= 0.5 ? `yes · ${yes.noul.toFixed(2)}` : `no · ${(1 - yes.noul).toFixed(2)}`) : null;
  const span = guard?.spans && Object.values(guard.spans).flat()[0];
  const spanText = span && (span.text.length > 10 ? `${span.text.slice(0, 9)}…` : span.text);
  const requests = [
    { text: "Agent turn reading", shortText: "Turn reading", kind: "label", model: reading?.model || cpuDefault,
      value: role?.choice ? `role: ${role.choice} · ${p}` : "role", short: role?.choice ? `${role.choice} · ${p}` : "role" },
    { text: "Guardrails", shortText: "Guardrails", kind: "yes/no", model: guard?.model || cpuDefault,
      value: answer ? `${question}: ${answer}` : question, short: answer || question },
    { text: "Guardrails", shortText: "Guardrails", kind: "span", model: guard?.model || cpuDefault,
      value: span ? `${span.label}: ${spanText}` : "personal data", short: span ? span.label : "personal data" },
  ];
  return { levels, turns, engine: { requests } };
}

// The header search: recipes, decision models, harnesses and judgment sets.
export function searchIndex(content) {
  const titles = categoryTitles(content);
  return [
    ...content.recipes.map((r) => ({
      type: "recipe", id: r.id, title: r.title, detail: `Routing recipe · ${titles[r.category] || r.category}`, href: `/r/${r.id}/`,
      icon: r.id, terms: [r.summary, ...r.tags, ...r.aliases, r.category].join(" "),
    })),
    ...content.decisionModels.map((dm) => ({
      type: "model", id: dm.id, title: dm.id, detail: `Decision model · ${[dm.parameters, dm.provider.name].filter(Boolean).join(" · ")}`, href: `/e/${dm.slug}/`,
      providerLogo: dm.provider.logoUrl, terms: [dm.description, dm.family, dm.provider.name, ...dm.modalities].join(" "),
    })),
    ...content.harnesses.map((h) => ({
      type: "harness", id: h.id, title: h.title, detail: `Harness · ${h.support.level === "supported" ? "Supported" : "Preview"}`, href: `/harnesses/${h.id}/`,
      logo: h.id, terms: [h.protocol, h.connect ? "connect" : "manual"].filter(Boolean).join(" "),
    })),
    ...content.judgments.map((j) => ({
      type: "judgment", id: j.id, title: j.title, detail: "Judgment set · Engine mode", href: `/engine/?judgment=${j.id}`,
      terms: [j.summary, ...j.requires.questionTypes, ...j.requires.modalities].join(" "),
    })),
  ];
}
