// The selection a page opens on: its query when it names valid choices, else the defaults.
// Pure, so the static HTML and the client agree.
import { CPU_ROUTING_GIB, decisionModelFor, fitNote } from "./router.js";
import { hardwareState, isHardwareSupported } from "./hardware.js";

const valid = (map, id) => (id && map[id] ? id : null);

function bySlug(map, slug) {
  if (!slug) return null;
  return Object.values(map).find((m) => m.slug === slug || m.id === slug)?.id || null;
}

function firstVerifiedHardware(hardware, dm) {
  const platforms = Object.entries(dm?.platforms || {}).filter(([, s]) => s === "verified").map(([p]) => p);
  for (const p of platforms) {
    const validated = dm.serving?.[p]?.validatedOn?.find((h) => isHardwareSupported(dm, hardware[h], hardware));
    if (validated) return validated;
    const any = Object.values(hardware).find((h) => h.platform === p && isHardwareSupported(dm, h, hardware));
    if (any) return any.id;
  }
  return null;
}

// Where a decision model is best shown first: the CPU for a small CPU-verified model, else a GPU
// it's verified and supported on (its validated hardware first), else any hardware it supports.
function preferredHardware(data, dm) {
  const small = dm && (dm.memoryGib || 0) <= CPU_ROUTING_GIB;
  if (data.hardware.cpu && small && dm.platforms?.cpu === "verified" && isHardwareSupported(dm, data.hardware.cpu, data.hardware)) return "cpu";
  for (const platform of Object.keys(dm?.platforms || {}).filter((p) => p !== "cpu")) {
    if (dm.platforms[platform] !== "verified") continue;
    const validated = dm.serving?.[platform]?.validatedOn?.find((h) => isHardwareSupported(dm, data.hardware[h], data.hardware));
    if (validated) return validated;
    const any = Object.values(data.hardware).find((h) => h.platform === platform && isHardwareSupported(dm, h, data.hardware));
    if (any) return any.id;
  }
  const anySupported = Object.values(data.hardware).find((h) => isHardwareSupported(dm, h, data.hardware));
  if (anySupported) return anySupported.id;
  return data.hardware.cpu ? "cpu" : Object.keys(data.hardware)[0];
}

// A style's old id names the style it became.
function renamedStyle(packs, id) {
  return id ? Object.values(packs).find((p) => (p.aliases || []).includes(id))?.id || null : null;
}

function switchNotice(data, fromId, hwId) {
  const prev = data.decisionModels[fromId];
  const hw = data.hardware[hwId];
  if (!prev || !hw) return null;
  const state = hardwareState(prev, hw, data.hardware);
  return {
    from: prev.title || prev.slug || prev.id,
    reason: state.reason || fitNote(prev, hw) || `Not supported on ${hw.displayName || hw.id}`,
  };
}

// Router mode: connect-x's query keys, then the recipe's defaults, never a model unsupported on
// the selected hardware. A style's old id opens the style it became (styleRenamedFrom), and an
// unsupported link decision_model moves to an eligible one and explains why (decisionModelSwitched).
export function routerSelection(data, query = {}) {
  const { recipe } = data;
  const renamed = valid(data.packs, query.style) ? null : renamedStyle(data.packs, query.style);
  const p = valid(data.packs, query.style) || renamed || valid(data.packs, recipe.defaultPack) || recipe.packs[0];
  const requestedDm = bySlug(data.decisionModels, query.decision_model);
  let dm = requestedDm;
  const hw = valid(data.hardware, query.hardware)
    || preferredHardware(data, data.decisionModels[dm || recipe.defaultDecisionModel]);
  let switched = null;
  if (!dm || !isHardwareSupported(data.decisionModels[dm], data.hardware[hw], data.hardware)) {
    const fallback = decisionModelFor(data, hw);
    if (requestedDm && fallback !== requestedDm) switched = switchNotice(data, requestedDm, hw);
    dm = fallback;
  }
  const harness = valid(data.harnesses, query.harness) || recipe.harnesses[0];
  const target = query.target === "kubernetes" ? "kubernetes" : "docker";
  return {
    pack: p,
    dm,
    hw,
    harness,
    target,
    ...(renamed ? { styleRenamedFrom: query.style } : {}),
    ...(switched ? { decisionModelSwitched: switched } : {}),
  };
}

// Apply a user change in the Router builder, using the same hardware eligibility rule as initial
// selection and recording why the decision model moved when new hardware doesn't support it.
export function updateRouterSelection(data, sel, patch) {
  const next = { ...sel, ...patch };
  if (patch.pack) delete next.styleRenamedFrom;
  if (patch.hw || patch.dm) delete next.decisionModelSwitched;
  if (patch.hw) {
    const prevDm = data.decisionModels[next.dm];
    const nextHw = data.hardware[patch.hw];
    if (!isHardwareSupported(prevDm, nextHw, data.hardware)) {
      const fallback = decisionModelFor(data, patch.hw);
      if (prevDm && fallback !== next.dm) next.decisionModelSwitched = switchNotice(data, next.dm, patch.hw);
      next.dm = fallback;
    }
  }
  return next;
}

// Engine mode: the link's hardware unless the model doesn't run there, else where it's verified.
export function engineSelection(data, query = {}) {
  const asked = valid(data.hardware, query.hardware);
  const runs = asked && isHardwareSupported(data.dm, data.hardware[asked], data.hardware);
  const hw = (runs ? asked : null) || firstVerifiedHardware(data.hardware, data.dm) || Object.keys(data.hardware)[0];
  const judgment = valid(data.judgments, query.judgment) || Object.keys(data.judgments)[0] || null;
  const target = query.target === "kubernetes" ? "kubernetes" : "docker";
  const replicas = Math.min(Math.max(parseInt(query.replicas, 10) || 1, 1), 8);
  const lang = ["curl", "python", "typescript"].includes(query.lang) ? query.lang : "curl";
  return { hw, judgment, target, replicas, lang };
}

export function readQuery(keys) {
  const sp = new URLSearchParams(window.location.search);
  return Object.fromEntries(keys.map((k) => [k, sp.get(k)]));
}
