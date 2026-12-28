// What the catalogs, the home page and the search need, taken from the loaded content at build time.
import { byId } from "./content.js";
import { hardwareState } from "./hardware.js";
import { modelLogo } from "./logos.js";
import { endsOf, sessionOf } from "./session.js";

// The home page's featured recipes, in this order, when the tree has them.
const FEATURED = ["software-engineering", "private-assistant", "research"];

function categoryTitles(content) {
  return Object.fromEntries(content.taxonomy.categories.map((c) => [c.id, c.title]));
}

// The support matrix: the contract's layers, each check with every listed harness's status.
export function supportMatrix(content) {
  const { layers, checks } = content.taxonomy.support;
  return {
    harnesses: content.harnesses.map((h) => ({
      id: h.id, title: h.title, vendor: h.vendor, protocol: h.protocol,
      level: h.support.level, done: h.support.done, applicable: h.support.applicable,
    })),
    layers: layers.map((layer) => ({
      ...layer,
      checks: checks.filter((c) => c.layer === layer.id).map((c) => ({
        ...c,
        cells: content.harnesses.map((h) => {
          const s = h.support.checks.find((x) => x.id === c.id);
          return { harness: h.id, status: s.status, note: s.note };
        }),
      })),
    })).filter((layer) => layer.checks.length > 0),
  };
}

const MODALITY_ORDER = ["text", "image", "video"];

// The memory a model needs, from its smallest format to its largest: "12–24 GiB", or "32 GiB" with one.
function memoryOf(formats) {
  const gib = formats.map((f) => f.memoryGib).filter(Boolean).sort((a, b) => a - b);
  if (!gib.length) return null;
  return `${gib[0] === gib.at(-1) ? gib[0] : `${gib[0]}–${gib.at(-1)}`} GiB`;
}

export function engineCatalog(content) {
  const models = content.decisionModels.map((dm) => ({
    id: dm.id,
    slug: dm.slug,
    title: dm.title,
    family: dm.family,
    familyTitle: dm.familyTitle,
    provider: dm.provider,
    isNew: dm.isNew,
    tagline: dm.tagline,
    size: dm.size,
    cover: dm.cover,
    formats: dm.formats.map((f) => ({ id: f.id, label: f.label, modelId: f.modelId })),
    description: dm.description,
    parameters: dm.parameters,
    parameterCount: dm.parameterCount,
    memory: memoryOf(dm.formats),
    platforms: dm.platforms,
    // Per platform, the first hardware it's verified on.
    verifiedOn: Object.fromEntries(content.taxonomy.platforms.map((p) => [p.id, Object.values(content.taxonomy.hardware)
      .find((h) => h.platform === p.id && hardwareState(dm, h).state === "verified")?.id || null])),
    modalities: dm.modalities,
    spans: dm.spans,
  }));
  return {
    models,
    providers: content.providers,
    platforms: content.taxonomy.platforms.map((p) => ({ id: p.id, title: p.title })),
    families: content.providers.flatMap((p) => p.families),
    modalities: MODALITY_ORDER.filter((m) => models.some((x) => x.modalities.includes(m))),
  };
}

// The recipes in the taxonomy's order of categories, each with what the home page shows of it: the
// field it's for (its summary's first words), its hardest and smallest example, and a session in
// every style it supports.
export function homeRecipes(content) {
  const order = content.taxonomy.categories.map((c) => c.id);
  const levels = content.taxonomy.levels;
  const rank = (r) => [order.indexOf(r.category), FEATURED.includes(r.id) ? 0 : 1];
  return [...content.recipes]
    .sort((a, b) => rank(a)[0] - rank(b)[0] || rank(a)[1] - rank(b)[1] || a.title.localeCompare(b.title))
    .map((r) => {
      const of = (packId) => [content.setups[r.id]?.[packId], byId(content.packs, packId), levels];
      return {
        id: r.id,
        title: r.title,
        category: r.category,
        field: r.summary.split(":")[0],
        ...endsOf(r, ...of(r.packs.default)),
        defaultStyle: r.packs.default,
        sessions: Object.fromEntries(r.packs.supported.filter((id) => byId(content.packs, id)).map((id) => [id, sessionOf(r, ...of(id))])),
      };
    });
}

// The styles, the default first.
export function styleChoices(content) {
  const first = byId(content.recipes, FEATURED[0])?.packs.default;
  return [...content.packs].sort((a, b) => (b.id === first ? 1 : 0) - (a.id === first ? 1 : 0)).map((p) => ({ id: p.id, title: p.title }));
}

// The header search: recipes, decision models and harnesses.
export function searchIndex(content) {
  const titles = categoryTitles(content);
  return [
    ...content.recipes.map((r) => ({
      type: "recipe", id: r.id, title: r.title, detail: `Routing recipe · ${titles[r.category] || r.category}`, href: `/r/${r.id}/`,
      icon: r.id, terms: [r.summary, ...r.tags, ...r.aliases, r.category].join(" "),
    })),
    ...content.decisionModels.map((dm) => ({
      type: "model", id: dm.id, title: dm.id, isNew: dm.isNew, formats: dm.formats.map((f) => ({ id: f.id, modelId: f.modelId })), detail: `Decision model · ${[dm.parameters, dm.provider.name].filter(Boolean).join(" · ")}`, href: `/e/${dm.slug}/`,
      providerLogo: dm.provider.logoUrl, terms: [dm.title, dm.description, dm.family, dm.provider.name, ...dm.modalities, ...dm.formats.map((f) => f.id)].join(" "),
    })),
    ...content.harnesses.map((h) => ({
      type: "harness", id: h.id, title: h.title, detail: `Harness · ${h.support.level === "supported" ? "Supported" : "Preview"}`, href: `/harnesses/${h.id}/`,
      logo: h.id, terms: [h.protocol, h.connect ? "connect" : "manual"].filter(Boolean).join(" "),
    })),
  ];
}
