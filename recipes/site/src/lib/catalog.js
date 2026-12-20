// What the two catalogs' cards and filters need, taken from the loaded content at build time.
import { answers, byId } from "./content.js";

// The home filter's groups: the taxonomy's categories, or its scenarios until a recipe has one.
function groups(content) {
  const byCategory = content.taxonomy.categories.length > 0 && content.recipes.some((r) => r.category);
  const list = byCategory ? content.taxonomy.categories : content.taxonomy.scenarios;
  return { key: byCategory ? "category" : "scenario", titles: Object.fromEntries(list.map((g) => [g.id, g.title])), list };
}

export function recipeCards(content) {
  const g = groups(content);
  return content.recipes.map((r) => ({
    id: r.id,
    title: r.title,
    summary: r.summary,
    group: r[g.key],
    groupTitle: g.titles[r[g.key]] || r[g.key],
    version: r.version,
    levels: r.levels.length,
    steps: r.ladder.length,
    defaultPack: byId(content.packs, r.packs.default)?.title || r.packs.default,
    harnesses: content.harnesses.length,
    connectVerified: connectAll(content, r.id),
  }));
}

export function recipeGroups(content) {
  const g = groups(content);
  const used = new Set(content.recipes.map((r) => r[g.key]));
  return g.list.filter((x) => used.has(x.id)).map((x) => ({ id: x.id, label: x.title }));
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

// Whether connect's Router check passed for every style and harness of a recipe.
function connectAll(content, recipeId) {
  const cells = Object.values(content.connect?.[recipeId] || {}).flatMap((byHarness) => Object.values(byHarness));
  return cells.length > 0 && cells.every(Boolean);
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
