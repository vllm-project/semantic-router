// The harness support contract: the taxonomy's checks, each harness's status for each, and the
// level that follows. Supported: every applicable check done. Preview: connect works and the
// Router identifies the harness, with its open checks listed. Nothing below Preview is listed.
export const STATUSES = ["done", "open", "not-applicable"];
export const PREVIEW_REQUIRES = ["connect", "identity"];

export const LEVELS = {
  supported: { title: "Supported", summary: "Every check that applies is done." },
  preview: { title: "Preview", summary: "It connects and the Router identifies it; the open checks are listed." },
};

export function contractOf(taxonomy) {
  const layers = (taxonomy.support_layers || []).map((l) => ({
    id: l.id, title: l.title || l.id, summary: l.summary || "",
  }));
  const checks = (taxonomy.support_checks || []).map((c, i) => ({
    id: c.id, number: i + 1, layer: c.layer, title: c.title || c.id, description: c.description || "",
  }));
  return { layers, checks };
}

// A check the harness doesn't declare is open.
export function supportOf(declared, contract) {
  const given = declared?.checks || {};
  const checks = contract.checks.map((c) => {
    const s = given[c.id] || {};
    const evidence = s.evidence || {};
    return {
      id: c.id,
      status: STATUSES.includes(s.status) ? s.status : "open",
      note: s.note || "",
      evidence: { test: evidence.test || null, docs: evidence.docs || null, versions: evidence.versions || [] },
    };
  });
  const applicable = checks.filter((c) => c.status !== "not-applicable");
  return {
    level: levelOf(checks),
    checks,
    done: applicable.filter((c) => c.status === "done").length,
    applicable: applicable.length,
  };
}

export function levelOf(checks) {
  if (checks.length === 0) return null;
  if (checks.every((c) => c.status !== "open")) return "supported";
  const status = Object.fromEntries(checks.map((c) => [c.id, c.status]));
  return PREVIEW_REQUIRES.every((id) => status[id] === "done") ? "preview" : null;
}

// The taxonomy's order of the harnesses the Router recognizes, then the rest by title.
export function harnessOrder(routerHarnesses) {
  const rank = (h) => {
    const i = routerHarnesses.indexOf(h.routerId);
    return i < 0 ? routerHarnesses.length : i;
  };
  return (a, b) => rank(a) - rank(b) || a.title.localeCompare(b.title);
}

// A test id that names a file in the repository links to it; anything else is shown as is.
export function testPath(test) {
  const m = /^([\w.\-/]+\.(?:py|go|mjs|js|ts|rs|sh|ya?ml))(?:::.+)?$/.exec(test || "");
  return m ? m[1] : null;
}
