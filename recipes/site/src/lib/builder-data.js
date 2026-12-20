// The compact data a page hands its client builder: only what the selectors and the commands
// read, keyed by id. Build time only.
import { answers, byId } from "./content.js";

const keyed = (items) => Object.fromEntries(items.filter(Boolean).map((x) => [x.id, x]));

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

export function routerData(content, recipe) {
  const judgmentSet = byId(content.judgments, recipe.decisionModel.judgment);
  const validated = recipe.decisionModel.validated.length
    ? recipe.decisionModel.validated.map((id) => byId(content.decisionModels, id))
    : content.decisionModels.filter((dm) => answers(dm, judgmentSet));
  return {
    recipe: {
      id: recipe.id,
      title: recipe.title,
      version: recipe.version,
      entrypoint: recipe.entrypoint,
      levels: recipe.levels,
      packs: recipe.packs.validated.filter((id) => byId(content.packs, id)),
      defaultPack: recipe.packs.default,
      defaultDecisionModel: recipe.decisionModel.default,
      harnesses: recipe.harnesses.filter((id) => byId(content.harnesses, id)),
    },
    packs: keyed(recipe.packs.validated.map((id) => byId(content.packs, id))),
    decisionModels: keyed(validated.filter(Boolean).map(dmCard)),
    hardware: content.taxonomy.hardware,
    platforms: content.taxonomy.platforms,
    harnesses: keyed(recipe.harnesses.map((id) => byId(content.harnesses, id))),
    levels: content.taxonomy.levels,
  };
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
