// A decision model's formats: the one it is published in first (BF16, say) and any others (FP8, INT4),
// each served by a model id of its own. A page's address names a format other than the first. Pure.

export function formatOf(dm, id) {
  return dm.formats.find((f) => f.id === id) || dm.formats[0];
}

// The model as one of its formats: that format's model id, memory, revision and verified hardware.
export function withFormat(dm, id) {
  const f = formatOf(dm, id);
  return { ...dm, id: f.modelId, precision: f.id, memoryGib: f.memoryGib, revision: f.revision, platforms: f.platforms, testedOn: f.testedOn };
}

// The query that opens a model's page on a format; none for its first.
export function formatQuery(dm, id) {
  return id && id !== dm.formats[0].id ? `format=${id}` : "";
}

// The format a search means: one of its words is in that format's model id and not in the model's own
// ("fp8", "mobius-1-flash-FP8").
export function namedFormat(formats, words) {
  const own = formats[0]?.modelId.toLowerCase() || "";
  return formats.slice(1).find((f) => words.some((w) => w.length > 1 && !own.includes(w) && f.modelId.toLowerCase().includes(w))) || null;
}
