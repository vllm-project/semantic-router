// The header search's matching: every word must appear in an entry's title, detail or terms;
// titles that start with or contain the query rank first, then recipes, models, harnesses and
// judgment sets in that order. Pure.

const TYPE_ORDER = { recipe: 0, model: 1, harness: 2, judgment: 3 };
export const SEARCH_LIMIT = 8;

function score(entry, words) {
  const title = entry.title.toLowerCase();
  const hay = `${title} ${entry.detail || ""} ${entry.terms || ""}`.toLowerCase();
  if (!words.every((w) => hay.includes(w))) return -1;
  const q = words.join(" ");
  return (title.startsWith(q) ? 4 : 0) + (title.includes(q) ? 2 : 0) + (words.every((w) => title.includes(w)) ? 1 : 0);
}

export function search(index, query, limit = SEARCH_LIMIT) {
  const words = String(query || "").toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  return index
    .map((e) => ({ e, s: score(e, words) }))
    .filter((x) => x.s >= 0)
    .sort((a, b) => b.s - a.s || (TYPE_ORDER[a.e.type] ?? 9) - (TYPE_ORDER[b.e.type] ?? 9) || a.e.title.localeCompare(b.e.title))
    .slice(0, limit)
    .map((x) => x.e);
}
