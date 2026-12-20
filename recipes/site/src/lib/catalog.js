// What the two catalogs' cards and filters need, taken from the loaded content at build time.
import { answers, byId } from "./content.js";

export function recipeCards(content) {
  const scenarios = Object.fromEntries(content.taxonomy.scenarios.map((s) => [s.id, s.title]));
  return content.recipes.map((r) => ({
    id: r.id,
    title: r.title,
    summary: r.summary,
    scenario: r.scenario,
    scenarioTitle: scenarios[r.scenario] || r.scenario,
    version: r.version,
    levels: r.levels.length,
    steps: r.ladder.length,
    defaultPack: r.packs.default,
    packs: r.packs.supported.map((id) => ({ id, title: byId(content.packs, id)?.title || id })),
    // One config serves every harness in the harness layer.
    harnesses: content.harnesses.map((h) => ({ id: h.id, title: h.title })),
    connectVerified: connectAll(content, r.id),
  }));
}

// Whether connect's Router check passed for every style and harness of a recipe.
function connectAll(content, recipeId) {
  const cells = Object.values(content.connect?.[recipeId] || {}).flatMap((byHarness) => Object.values(byHarness));
  return cells.length > 0 && cells.every(Boolean);
}

export function recipeFacets(content) {
  const used = (pick) => new Set(content.recipes.flatMap(pick));
  const scenarios = used((r) => [r.scenario]);
  const packs = used((r) => r.packs.supported);
  return {
    scenario: content.taxonomy.scenarios.filter((s) => scenarios.has(s.id)).map((s) => ({ id: s.id, label: s.title })),
    harness: content.harnesses.map((h) => ({ id: h.id, label: h.title })),
    pack: content.packs.filter((p) => packs.has(p.id)).map((p) => ({ id: p.id, label: p.title })),
  };
}

export function engineCatalog(content) {
  const models = content.decisionModels.map((dm) => ({
    id: dm.id,
    slug: dm.slug,
    title: dm.title,
    family: dm.family,
    description: dm.description,
    parameters: dm.parameters,
    memoryGib: dm.memoryGib,
    platforms: dm.platforms,
    questionTypes: dm.questionTypes,
    modalities: dm.modalities,
    spans: dm.spans,
    judgments: content.judgments.filter((j) => answers(dm, j)).map((j) => j.id),
  }));
  return {
    models,
    judgments: content.judgments.map((j) => ({
      id: j.id, title: j.title, summary: j.summary, requires: j.requires,
      models: models.filter((m) => m.judgments.includes(j.id)).length,
    })),
    platforms: content.taxonomy.platforms.map((p) => ({ id: p.id, title: p.title })),
    families: [...new Set(models.map((m) => m.family))],
  };
}
