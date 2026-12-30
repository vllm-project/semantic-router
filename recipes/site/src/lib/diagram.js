// The map of a recipe: every kind of new task in the recipe's own examples, each led to the level or
// pool it goes to, and what the next turns of a session do. Pure, so the static HTML and the client
// draw the same thing.
import { GROUPS, MOVES, groupOf, ruleText } from "./rules.js";

// What a session move is called, the ones that climb first.
export const MOVE_TITLES = [
  { id: "up", title: "One step up" },
  { id: "keep", title: "The same model" },
  { id: "next_model", title: "Another model" },
  { id: "down", title: "One step down" },
];

// recipe: the page's recipe (decisions with rules, moves and an example each); setup: compose.py's
// setup() for one style; levels: the taxonomy's levels, cheapest first.
export function mapModel(recipe, setup, levels) {
  const bySetup = Object.fromEntries((setup?.decisions || []).map((d) => [d.name, d]));
  const decisions = recipe.decisions.map((d) => {
    const s = bySetup[d.name] || {};
    const binding = s.binding || recipe.bindings?.[d.name] || {};
    const step = (s.steps || [])[0] || null;
    const level = step?.level || binding.start;
    return {
      name: d.name,
      description: d.description,
      example: d.example || d.description,
      group: d.group || groupOf(d),
      rule: d.rule || ruleText(d.rules, recipe.signals),
      move: d.move || null,
      target: d.move || binding.ladder ? null : binding.pool ? `pool:${binding.pool}` : level ? `level:${level}` : null,
      effort: step?.effort || binding.effort || null,
      models: step?.recommended || [],
    };
  });

  const used = new Set(decisions.map((d) => d.target).filter(Boolean));
  const modelsOf = (id) => (id.startsWith("pool:") ? setup?.pools?.[id.slice(5)] : setup?.levels?.[id.slice(6)]) || [];
  // A pool is drawn in the color of the level that starts with its first model, but for a pool of
  // models that see pictures.
  const colorOf = (id) => (id.startsWith("level:") ? id.slice(6)
    : id === "pool:vision" ? "vision" : recipe.levels.find((l) => (setup?.levels?.[l] || [])[0] === modelsOf(id)[0]) || recipe.levels[0]);
  const targets = [
    ...[...recipe.levels].reverse().map((id) => `level:${id}`).filter((id) => used.has(id)),
    ...[...used].filter((id) => id.startsWith("pool:")).sort((a, b) => Number(a === "pool:vision") - Number(b === "pool:vision")),
  ].map((id) => ({
    id, color: colorOf(id), models: modelsOf(id),
    title: id.startsWith("pool:") ? poolTitle(id.slice(5)) : levels.find((l) => l.id === id.slice(6))?.title || id.slice(6),
  }));

  // Pictures last, so their way to the vision models crosses no other.
  const place = (d) => targets.findIndex((t) => t.id === d.target);
  const groups = [...GROUPS.filter((g) => g.id !== "pictures"), ...GROUPS.filter((g) => g.id === "pictures")]
    .map((g) => ({ ...g, decisions: decisions.filter((d) => d.group === g.id && d.target).sort((a, b) => place(a) - place(b)) }))
    .filter((g) => g.decisions.length);
  const moves = MOVE_TITLES.map((m) => ({ ...m, decisions: decisions.filter((d) => d.move === m.id) })).filter((m) => m.decisions.length);
  return { decisions, groups, targets, moves };
}

function poolTitle(id) {
  const words = id.split("-").join(" ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function stepText(d, title = (id) => id) {
  if (d.move) return MOVES[d.move] ? `Moves to ${MOVES[d.move]}` : `Moves ${d.move}`;
  if (!d.target) return "Answers without a model";
  return d.target.startsWith("pool:") ? poolTitle(d.target.slice(5)) : `${title(d.target.slice(6))}${d.effort ? `, ${d.effort} effort` : ""}`;
}

export const GEOMETRY = { width: 300, row: 46, groupGap: 22, strand: 14, slot: 66, flat: 26 };

const strand = (y0, y1, g) => {
  const [a, b] = [g.flat, g.width - g.flat];
  const mid = (a + b) / 2;
  const edge = (o) => `M0,${y0 + o}L${a},${y0 + o}C${mid},${y0 + o} ${mid},${y1 + o} ${b},${y1 + o}L${g.width},${y1 + o}`;
  const back = (o) => `L${g.width},${y1 + o}L${b},${y1 + o}C${mid},${y1 + o} ${mid},${y0 + o} ${a},${y0 + o}L0,${y0 + o}Z`;
  return { line: edge(0), body: edge(-g.strand / 2) + back(g.strand / 2) };
};

// Rows of one height with a gap between the kinds; the targets spread over the same height, each as
// thick as the strands that end there, in the rows' order.
export function layoutMap(model, g = GEOMETRY) {
  let y = 0;
  const rows = [];
  model.groups.forEach((group, gi) => {
    if (gi) y += g.groupGap;
    group.decisions.forEach((d, di) => {
      rows.push({ ...d, groupTitle: di ? null : group.title, y: y + g.row / 2 });
      y += g.row;
    });
  });
  const height = y;
  const count = (t) => rows.filter((r) => r.target === t.id).length;
  const slots = model.targets.map((t) => Math.max(count(t) * g.strand, g.slot));
  const gap = Math.max(height - slots.reduce((n, s) => n + s, 0), 0) / Math.max(model.targets.length, 1);
  let ty = gap / 2;
  const targets = model.targets.map((t, i) => {
    const out = { ...t, y: ty + slots[i] / 2, h: count(t) * g.strand };
    ty += slots[i] + gap;
    return out;
  });
  const filled = Object.fromEntries(targets.map((t) => [t.id, t.y - t.h / 2 + g.strand / 2]));
  const strands = rows.map((r) => {
    const t = targets.find((x) => x.id === r.target);
    const to = filled[t.id];
    filled[t.id] += g.strand;
    return { name: r.name, target: t.id, color: t.color, rise: Math.abs(to - r.y), ...strand(r.y, to, g) };
  });
  return { width: g.width, height, rows, targets, strands };
}
