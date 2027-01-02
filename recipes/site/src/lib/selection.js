// The selection a page opens on: its query when it names valid choices, else the defaults.
// Pure, so the static HTML and the client agree.
import { CPU_ROUTING_GIB, decisionModelFor, memoryFit } from "./router.js";
import { formatOf, withFormat } from "./formats.js";
import { hardwareState } from "./hardware.js";

const valid = (map, id) => (id && map[id] ? id : null);

function bySlug(map, slug) {
  if (!slug) return null;
  return Object.values(map).find((m) => m.slug === slug || m.id === slug)?.id || null;
}

function firstVerifiedHardware(hardware, dm) {
  const platforms = Object.entries(dm?.platforms || {}).filter(([, s]) => s === "verified").map(([p]) => p);
  for (const p of platforms) {
    // A format can be verified on less hardware than the model's own.
    const validated = (dm.serving?.[p]?.validatedOn || []).filter((h) => hardware[h]);
    const best = validated.find((h) => hardwareState(dm, hardware[h]).state === "verified") || validated[0];
    if (best) return best;
    const any = Object.values(hardware).find((h) => h.platform === p);
    if (any) return any.id;
  }
  return null;
}

// Where a decision model is best shown first: the CPU for a small CPU-verified model, else a GPU
// it's verified and fits on, its validated hardware first.
function preferredHardware(data, dm) {
  const small = dm && (dm.memoryGib || 0) <= CPU_ROUTING_GIB;
  if (data.hardware.cpu && small && dm.platforms?.cpu === "verified") return "cpu";
  for (const platform of Object.keys(dm?.platforms || {}).filter((p) => p !== "cpu")) {
    if (dm.platforms[platform] !== "verified") continue;
    const validated = dm.serving?.[platform]?.validatedOn?.find((h) => data.hardware[h] && memoryFit(dm, data.hardware[h]).ok);
    if (validated) return validated;
    const any = Object.values(data.hardware).find((h) => h.platform === platform && memoryFit(dm, h).ok);
    if (any) return any.id;
  }
  return data.hardware.cpu ? "cpu" : Object.keys(data.hardware)[0];
}

// A style's old id names the style it became.
function renamedStyle(packs, id) {
  return id ? Object.values(packs).find((p) => (p.aliases || []).includes(id))?.id || null : null;
}

// Router mode: connect-x's query keys, then the recipe's defaults, never a model that doesn't run there.
// A style's old id opens the style it became, and says so (styleRenamedFrom).
export function routerSelection(data, query = {}) {
  const { recipe } = data;
  const renamed = valid(data.packs, query.style) ? null : renamedStyle(data.packs, query.style);
  const p = valid(data.packs, query.style) || renamed || valid(data.packs, recipe.defaultPack) || recipe.packs[0];
  const requested = bySlug(data.decisionModels, query.decision_model);
  const hw = valid(data.hardware, query.hardware)
    || preferredHardware(data, data.decisionModels[requested || recipe.defaultDecisionModel]);
  const dm = decisionModelFor(data, hw, requested);
  const harness = valid(data.harnesses, query.harness) || recipe.harnesses[0];
  const target = query.target === "kubernetes" ? "kubernetes" : "docker";
  return { pack: p, dm, hw, harness, target, ...(requested && requested !== dm ? { switchedFrom: requested } : {}), ...(renamed ? { styleRenamedFrom: query.style } : {}) };
}

// One worker per GPU, so a GPU node takes no more replicas than it has; CPU workers share the host.
export const maxReplicas = (hw) => (hw && hw.platform !== "cpu" ? Math.max(hw.gpuCount || 0, 1) : 8);

// The replica count this hardware can run, and the count asked for when it had to be lowered.
export function fitReplicas(asked, hw) {
  const replicas = Math.min(asked, maxReplicas(hw));
  return { replicas, ...(replicas < asked ? { loweredFrom: asked } : {}) };
}

// Engine mode: the link's format, else the model's own; and the link's hardware unless that format
// doesn't run there, else where it's verified.
export function engineSelection(data, query = {}) {
  const format = formatOf(data.dm, query.format).id;
  const dm = withFormat(data.dm, format);
  const asked = valid(data.hardware, query.hardware);
  const runs = asked && hardwareState(dm, data.hardware[asked], data.hardware).state !== "unsupported";
  const hw = (runs ? asked : null) || firstVerifiedHardware(data.hardware, dm) || Object.keys(data.hardware)[0];
  const target = query.target === "kubernetes" ? "kubernetes" : "docker";
  const wanted = Math.min(Math.max(parseInt(query.replicas, 10) || 1, 1), 8);
  const lang = ["curl", "python", "typescript"].includes(query.lang) ? query.lang : "curl";
  return { format, hw, target, ...fitReplicas(wanted, data.hardware[hw]), lang };
}

export function readQuery(keys) {
  const sp = new URLSearchParams(window.location.search);
  return Object.fromEntries(keys.map((k) => [k, sp.get(k)]));
}
