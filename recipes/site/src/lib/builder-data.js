// The compact data a page hands its client builder: only what the selectors, the diagram and
// the commands read, keyed by id. Build time only.
import { answers, byId } from "./content.js";
import { groupOf, ruleText } from "./rules.js";

const keyed = (items) => Object.fromEntries(items.filter(Boolean).map((x) => [x.id, x]));

// The decision models that can run a recipe: every one that answers its judgment set. A page
// offers those that fit the chosen hardware.
export function decisionModelsFor(content, recipe) {
  const judgmentSet = byId(content.judgments, recipe.decisionModel.judgment);
  return content.decisionModels.filter((dm) => answers(dm, judgmentSet));
}

function dmCard(dm) {
  return {
    id: dm.id,
    slug: dm.slug,
    title: dm.title,
    family: dm.family,
    familyTitle: dm.familyTitle,
    provider: dm.provider,
    description: dm.description,
    parameters: dm.parameters,
    memoryGib: dm.memoryGib,
    platforms: dm.platforms,
    serving: dm.serving,
    questionTypes: dm.questionTypes,
    modalities: dm.modalities,
    spans: dm.spans,
    records: dm.records,
    referencesUrl: dm.referencesUrl,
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

// What the diagram reads of a style's setup(): each decision's binding and the step it starts on
// (a ladder move starts on none), and the style's levels and pools.
function diagramSetup(setup) {
  if (!setup) return null;
  return {
    levels: setup.levels,
    pools: setup.pools,
    decisions: setup.decisions.map((d) => ({
      name: d.name,
      binding: d.binding,
      steps: d.binding?.ladder ? [] : (d.steps || []).slice(0, 1).map((s) => ({ level: s.level, pool: s.pool, effort: s.effort, recommended: s.recommended })),
    })),
  };
}

export function routerData(content, recipe) {
  const supported = recipe.packs.supported.filter((id) => byId(content.packs, id));
  const setups = content.setups[recipe.id] || {};
  return {
    recipe: {
      id: recipe.id,
      title: recipe.title,
      version: recipe.version,
      entrypoint: recipe.entrypoint,
      levels: recipe.levels,
      packs: supported,
      defaultPack: recipe.packs.default,
      defaultDecisionModel: recipe.decisionModel.default,
      decisionModelDefaults: recipe.decisionModel.defaults,
      harnesses: content.harnesses.map((h) => h.id),
      prompts: recipe.prompts,
      examplePrompt: recipe.examplePrompt,
      // What the diagram draws: each decision's group, rule in words, move and example prompts,
      // and the ladder.
      decisions: recipe.decisions.map((d) => ({
        name: d.name, description: d.description, move: d.move, prompts: d.prompts,
        group: groupOf(d), rule: ruleText(d.rules, recipe.signals),
      })),
      ladder: recipe.ladder,
      bindings: recipe.bindings,
    },
    packs: keyed(supported.map((id) => byId(content.packs, id))),
    decisionModels: keyed(decisionModelsFor(content, recipe).map(dmCard)),
    hardware: content.taxonomy.hardware,
    platforms: content.taxonomy.platforms,
    harnesses: keyed(content.harnesses.map(harnessCard)),
    levels: content.taxonomy.levels,
    // style -> what the diagram reads of compose.py's setup().
    setups: Object.fromEntries(Object.entries(setups).map(([style, s]) => [style, diagramSetup(s)])),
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
