// A session on a recipe: five of its own example turns, each on the level the recipe sends it to.
// The home page's stage draws it, for every recipe and style. Pure.
import { modelLogo, modelTitle } from "./logos.js";

// A plan, a request to think harder, the work, an approval, a quick question; a recipe that keeps
// private work apart opens with that.
const TURNS = ["plan", "deeper", "implement", "keep-satisfied", "quick-free"];
const PRIVATE_TURNS = ["private", "plan-hard", "deeper", "implement", "quick-free"];

// The first clause of a long prompt, with an ellipsis for the rest; a question stands alone.
export function firstClause(text, max = 72) {
  const t = String(text || "").trim().replace(/\s+/g, " ");
  const question = t.indexOf("? ");
  if (question >= 12 && question < max) return t.slice(0, question + 1);
  if (t.length <= max) return t;
  const head = t.slice(0, max + 1);
  const at = [...head.matchAll(/[:;] /g)].map((m) => m.index).find((i) => i >= 24)
    ?? [...head.matchAll(/, | and /g)].map((m) => m.index).filter((i) => i >= 24).at(-1)
    ?? head.lastIndexOf(" ");
  return `${t.slice(0, at).replace(/[.,:;]$/, "")}…`;
}

function model(pack, id) {
  return id ? { id, title: modelTitle(id, pack.models[id]?.hfId), logo: modelLogo(id) } : null;
}

// The level a decision starts on. A pool's turn runs on the level whose first model the pool names first.
function startOf(name, recipe, setup, pack) {
  const step = setup?.decisions.find((d) => d.name === name)?.steps?.[0];
  if (!step) return null;
  if (step.level) return { level: step.level, effort: step.effort || null };
  const first = (step.recommended || [])[0];
  const level = recipe.levels.find((l) => (pack.levels[l] || [])[0] === first);
  return level ? { level, effort: null } : null;
}

// One step along the ladder from where the session is, the effort first.
function stepFrom(at, recipe, by) {
  const ladder = recipe.ladder.map((s) => ({ level: String(s.model).split(".")[0], effort: s.effort || null }));
  const exact = ladder.findIndex((s) => s.level === at.level && s.effort === at.effort);
  const i = exact >= 0 ? exact : ladder.findIndex((s) => s.level === at.level);
  return ladder[Math.min(Math.max(i + by, 0), ladder.length - 1)] || at;
}

const MOVE = { up: 1, down: -1, keep: 0 };

// recipe: content.js's; setup: compose.py's setup() for the style; levels: the taxonomy's, cheapest first.
export function sessionOf(recipe, setup, pack, levels) {
  const has = (name) => recipe.decisions.some((d) => d.name === name) && recipe.turns[name];
  const names = (PRIVATE_TURNS.every(has) ? PRIVATE_TURNS : TURNS).filter(has);
  const lanes = [...levels].reverse().filter((l) => recipe.levels.includes(l.id))
    .map((l) => ({ id: l.id, title: l.title, model: model(pack, (pack.levels[l.id] || [])[0]) }));
  const turns = [];
  let at = null;
  for (const name of names) {
    const move = recipe.decisions.find((d) => d.name === name).move;
    at = move ? at && stepFrom(at, recipe, MOVE[move] ?? 0) : startOf(name, recipe, setup, pack);
    if (!at) continue;
    turns.push({ name, text: firstClause(recipe.turns[name]), lane: lanes.findIndex((l) => l.id === at.level) });
  }
  return { lanes, turns: turns.filter((t) => t.lane >= 0) };
}

// What a recipe is for, in its own two examples: its hardest plan and its smallest question, each
// with the model it goes to.
export function endsOf(recipe, setup, pack, levels) {
  const end = (name, max) => {
    const at = recipe.turns[name] && startOf(name, recipe, setup, pack);
    if (!at) return null;
    return { text: firstClause(recipe.turns[name], max), level: at.level, levelTitle: levels.find((l) => l.id === at.level)?.title, model: model(pack, (pack.levels[at.level] || [])[0]) };
  };
  return { hard: end("plan-hard", 100), small: end("quick-free", 100) };
}
