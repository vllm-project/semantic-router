// The compact data a page hands its client builder: only what the selectors and the commands
// read, keyed by id. Build time only.
import { answers, byId } from "./content.js";

const keyed = (items) => Object.fromEntries(items.filter(Boolean).map((x) => [x.id, x]));

// The decision models a recipe offers: its supported list, else every model that answers the
// recipe's judgment set.
export function decisionModelsFor(content, recipe) {
  if (recipe.decisionModel.supported.length) {
    return recipe.decisionModel.supported.map((id) => content.decisionModels.find((dm) => dm.id === id || dm.slug === id)).filter(Boolean);
  }
  const judgmentSet = byId(content.judgments, recipe.decisionModel.judgment);
  return content.decisionModels.filter((dm) => answers(dm, judgmentSet));
}

function dmCard(dm) {
  return {
    id: dm.id,
    slug: dm.slug,
    title: dm.title,
    family: dm.family,
    description: dm.description,
    parameters: dm.parameters,
    memoryGib: dm.memoryGib,
    platforms: dm.platforms,
    serving: dm.serving,
    questionTypes: dm.questionTypes,
    modalities: dm.modalities,
    spans: dm.spans,
  };
}

function harnessCard(h) {
  return {
    id: h.id,
    title: h.title,
    connect: h.connect,
    manual: h.manual,
    docs: h.docs,
    verifiedWith: h.verifiedWith,
    level: h.support.level,
    done: h.support.done,
    applicable: h.support.applicable,
  };
}

export function routerData(content, recipe) {
  const validated = decisionModelsFor(content, recipe);
  return {
    recipe: {
      id: recipe.id,
      title: recipe.title,
      version: recipe.version,
      entrypoint: recipe.entrypoint,
      levels: recipe.levels,
      packs: recipe.packs.supported.filter((id) => byId(content.packs, id)),
      defaultPack: recipe.packs.default,
      defaultDecisionModel: recipe.decisionModel.default,
      decisionModelDefaults: recipe.decisionModel.defaults,
      harnesses: content.harnesses.map((h) => h.id),
    },
    packs: keyed(recipe.packs.supported.map((id) => byId(content.packs, id))),
    decisionModels: keyed(validated.filter(Boolean).map(dmCard)),
    hardware: content.taxonomy.hardware,
    platforms: content.taxonomy.platforms,
    harnesses: keyed(content.harnesses.map(harnessCard)),
    levels: content.taxonomy.levels,
    // style -> harness -> whether connect's Router check passed; null when the matrix didn't run.
    connect: content.connect ? content.connect[recipe.id] || {} : null,
  };
}

// How many of a recipe's style and harness pairs connect's check passed, or null without a matrix.
export function connectSummary(content, recipe) {
  if (!content.connect) return null;
  const cells = Object.values(content.connect[recipe.id] || {}).flatMap((byHarness) => Object.values(byHarness));
  return { passed: cells.filter(Boolean).length, total: cells.length };
}

export function engineData(content, dm) {
  return {
    dm: { ...dmCard(dm), revision: dm.revision, precision: dm.precision },
    judgments: keyed(content.judgments.filter((j) => answers(dm, j)).map((j) => ({
      id: j.id, title: j.title, summary: j.summary, request: j.request, sample: j.sample, requires: j.requires,
    }))),
    hardware: content.taxonomy.hardware,
    platforms: content.taxonomy.platforms,
  };
}
