// The selection a page opens on: its query when it names valid choices, else the defaults.
// Pure, so the static HTML and the client agree.

const valid = (map, id) => (id && map[id] ? id : null);

function bySlug(map, slug) {
  if (!slug) return null;
  return Object.values(map).find((m) => m.slug === slug || m.id === slug)?.id || null;
}

function firstVerifiedHardware(hardware, dm) {
  const platforms = Object.entries(dm?.platforms || {}).filter(([, s]) => s === "verified").map(([p]) => p);
  for (const p of platforms) {
    const validated = dm.serving?.[p]?.validatedOn?.find((h) => hardware[h]);
    if (validated) return validated;
    const any = Object.values(hardware).find((h) => h.platform === p);
    if (any) return any.id;
  }
  return null;
}

// Router mode: the pack comes from the path; the rest from connect-x's query keys.
export function routerSelection(data, query = {}, pack = null) {
  const { recipe } = data;
  const p = valid(data.packs, pack) || valid(data.packs, recipe.defaultPack) || recipe.packs[0];
  const dm = bySlug(data.decisionModels, query.decision_model)
    || valid(data.decisionModels, recipe.defaultDecisionModel) || Object.keys(data.decisionModels)[0];
  const hw = valid(data.hardware, query.hardware) || firstVerifiedHardware(data.hardware, data.decisionModels[dm])
    || Object.keys(data.hardware)[0];
  const harness = valid(data.harnesses, query.harness) || recipe.harnesses[0];
  const target = query.target === "kubernetes" ? "kubernetes" : "docker";
  return { pack: p, dm, hw, harness, target };
}

export function engineSelection(data, query = {}) {
  const hw = valid(data.hardware, query.hardware) || firstVerifiedHardware(data.hardware, data.dm) || Object.keys(data.hardware)[0];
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
