// The header search's matching: every word must appear in an entry's title, detail or terms;
// the entry the query names ranks first, then titles that start with or contain it, then recipes,
// models and harnesses in that order, the new models before the others and in their own order. A
// model is one result: when the words name one of its formats ("fp8", "mobius-1-flash-FP8"), it
// opens on that format. Pure.
import { namedFormat } from "./formats.js";

const TYPE_ORDER = { recipe: 0, model: 1, harness: 2 };
export const SEARCH_LIMIT = 8;

function score(entry, words) {
  const title = entry.title.toLowerCase();
  const ids = (entry.formats || []).map((f) => f.modelId).join(" ");
  const hay = `${title} ${entry.detail || ""} ${entry.terms || ""} ${ids} ${entry.isNew ? "new" : ""}`.toLowerCase();
  if (!words.every((w) => hay.includes(w))) return -1;
  const q = words.join(" ");
  return (title === q || title.endsWith(`/${q}`) ? 8 : 0) + (title.startsWith(q) ? 4 : 0) + (title.includes(q) ? 2 : 0) + (words.every((w) => title.includes(w)) ? 1 : 0);
}

function onItsFormat(entry, words) {
  const format = entry.formats && namedFormat(entry.formats, words);
  return format ? { ...entry, title: format.modelId, href: `${entry.href}?format=${format.id}` } : entry;
}

export function search(index, query, limit = SEARCH_LIMIT) {
  const words = String(query || "").toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  return index
    .map((e) => ({ e, s: score(e, words) }))
    .filter((x) => x.s >= 0)
    .sort((a, b) => b.s - a.s || (TYPE_ORDER[a.e.type] ?? 9) - (TYPE_ORDER[b.e.type] ?? 9)
      || (b.e.isNew ? 1 : 0) - (a.e.isNew ? 1 : 0) || (a.e.isNew ? 0 : a.e.title.localeCompare(b.e.title)))
    .slice(0, limit)
    .map((x) => onItsFormat(x.e, words));
}
