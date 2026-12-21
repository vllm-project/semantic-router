// The recipe diagram: an agent's turns -> the recipe's decisions, grouped by role -> the step each
// starts on (a level or a pool) or the session move it makes. Widths are the recipe's example
// prompts (probes.yaml), each on the decision it's written for, so no width stands for traffic.
// Pure, so the static HTML and the client draw the same thing.
import { GROUPS, MOVES, groupOf, ruleText } from "./rules.js";

// recipe: the page's recipe (decisions with rules, moves and prompt counts); setup: compose.py's
// setup() for one style; levels: the taxonomy's levels, cheapest first.
export function diagramModel(recipe, setup, levels) {
  const bySetup = Object.fromEntries((setup?.decisions || []).map((d) => [d.name, d]));
  const decisions = recipe.decisions.map((d) => {
    const s = bySetup[d.name] || {};
    const binding = s.binding || recipe.bindings?.[d.name] || {};
    const step = (s.steps || [])[0] || null;
    let target;
    if (binding.ladder) target = "moves";
    else if (binding.pool) target = `pool:${binding.pool}`;
    else if (step?.level || binding.start) target = `level:${step?.level || binding.start}`;
    else target = "answers";
    return {
      name: d.name,
      description: d.description,
      group: d.group || groupOf(d),
      rule: d.rule || ruleText(d.rules, recipe.signals),
      move: d.move || null,
      prompts: d.prompts || 0,
      target,
      effort: step?.effort || binding.effort || null,
      models: step?.recommended || [],
    };
  });

  // A recipe without probes is drawn at structural widths: one unit per decision.
  const total = decisions.reduce((n, d) => n + d.prompts, 0);
  for (const d of decisions) d.w = total ? Math.max(d.prompts, 0.5) : 1;

  const groups = GROUPS.map((g) => ({ ...g, decisions: decisions.filter((d) => d.group === g.id) }))
    .filter((g) => g.decisions.length);

  const used = new Set(decisions.map((d) => d.target));
  const levelTitle = Object.fromEntries(levels.map((l) => [l.id, l.title]));
  // A level no decision starts on is drawn when the ladder climbs through it (session moves reach it).
  const onLadder = new Set((recipe.ladder || []).map((s) => String(s.model).split(".")[0]));
  const targets = [
    ...[...recipe.levels].reverse().filter((id) => used.has(`level:${id}`) || onLadder.has(id)).map((id) => ({
      id: `level:${id}`, kind: "level", level: id, title: levelTitle[id] || id, models: setup?.levels?.[id] || [],
    })),
    ...[...used].filter((t) => t.startsWith("pool:")).map((id) => ({
      id, kind: "pool", title: `${poolTitle(id.slice(5))} pool`, models: setup?.pools?.[id.slice(5)] || [],
    })),
    ...(used.has("moves") ? [{ id: "moves", kind: "moves", title: "Session's step", models: [] }] : []),
    ...(used.has("answers") ? [{ id: "answers", kind: "answers", title: "Answers itself", models: [] }] : []),
  ].map((t) => {
    const into = decisions.filter((d) => d.target === t.id);
    return { ...t, value: into.reduce((n, d) => n + d.w, 0), prompts: into.reduce((n, d) => n + d.prompts, 0), decisions: into.length };
  });

  return { total, weighting: total ? "probes" : "structure", groups, targets, decisions };
}

function poolTitle(id) {
  const words = id.split("-").join(" ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function stepText(d, title = (id) => id) {
  if (d.move) return MOVES[d.move] ? `Moves to ${MOVES[d.move]}` : `Moves ${d.move}`;
  if (d.target === "answers") return "Answers without a model";
  const where = d.target.startsWith("pool:") ? `${poolTitle(d.target.slice(5))} pool` : `${title(d.target.slice(6))}${d.effort ? `, ${d.effort} effort` : ""}`;
  return where;
}

const band = (x0, y0t, y0b, x1, y1t, y1b) => {
  const xm = (x0 + x1) / 2;
  return `M${x0},${y0t}C${xm},${y0t} ${xm},${y1t} ${x1},${y1t}L${x1},${y1b}C${xm},${y1b} ${xm},${y0b} ${x0},${y0b}Z`;
};

// slot: the least height a node takes in its column, so two-line labels never touch.
export const GEOMETRY = { width: 1000, bar: 12, left: 150, middle: 460, right: 790, unit: 12, groupGap: 12, decisionGap: 2, targetGap: 10, emptyTarget: 6, slot: 30, pad: 8 };

export function layoutDiagram(model, g = GEOMETRY) {
  const u = g.unit;
  // Middle column: groups with their decisions, top to bottom, each centered in its slot.
  let y = g.pad;
  const decisions = {};
  const groups = model.groups.map((grp, gi) => {
    if (gi) y += g.groupGap;
    const h = grp.decisions.reduce((n, d) => n + d.w * u, 0) + g.decisionGap * (grp.decisions.length - 1);
    const top = y + Math.max(g.slot - h, 0) / 2;
    let dy = top;
    grp.decisions.forEach((d, di) => {
      if (di) dy += g.decisionGap;
      const dh = d.w * u;
      decisions[d.name] = { ...d, x: g.middle, y: dy, h: dh };
      dy += dh;
    });
    y += Math.max(h, g.slot);
    return { ...grp, y: top, h };
  });
  const middleHeight = y;

  // Right column: the steps, each as tall as the prompts that land there.
  y = g.pad;
  const targets = model.targets.map((t, ti) => {
    if (ti) y += g.targetGap;
    const h = t.value ? t.value * u : g.emptyTarget;
    const out = { ...t, x: g.right, y: y + Math.max(g.slot - h, 0) / 2, h, empty: !t.value };
    y += Math.max(h, g.slot);
    return out;
  });
  const rightHeight = y;
  const height = Math.max(middleHeight, rightHeight) + g.pad;

  // Left column: one bar, centered, split in the middle column's order.
  const order = groups.flatMap((grp) => grp.decisions.map((d) => decisions[d.name]));
  const leftH = order.reduce((n, d) => n + d.h, 0);
  const left = { x: g.left, y: (height - leftH) / 2, h: leftH };

  const links = [];
  let ly = left.y;
  const filled = Object.fromEntries(targets.map((t) => [t.id, t.y]));
  for (const d of order) {
    links.push({ id: `in:${d.name}`, decision: d.name, group: d.group, d: band(left.x + g.bar, ly, ly + d.h, d.x, d.y, d.y + d.h) });
    ly += d.h;
    const t = targets.find((x) => x.id === d.target);
    if (t && !t.empty) {
      const ty = filled[t.id];
      links.push({ id: `out:${d.name}`, decision: d.name, group: d.group, target: t.id, d: band(d.x + g.bar, d.y, d.y + d.h, t.x, ty, ty + d.h) });
      filled[t.id] = ty + d.h;
    }
  }
  return { width: g.width, height, bar: g.bar, left, groups, decisions: order, targets, links };
}
