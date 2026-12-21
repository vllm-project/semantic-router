// The two things the site takes out of a recipe's Markdown: the model card's first paragraph
// (the card and header summary) and the CHANGELOG's entries (the changelog pages).

export function summaryOf(markdown) {
  const lines = String(markdown || "").split("\n");
  const paragraph = [];
  let fence = false;
  for (const line of lines) {
    if (/^\s*```/.test(line)) fence = !fence;
    if (fence) continue;
    const text = line.trim();
    if (!text) {
      if (paragraph.length) break;
      continue;
    }
    if (/^(#|\||[-*] |>|!\[|<)/.test(text)) {
      if (paragraph.length) break;
      continue;
    }
    paragraph.push(text);
  }
  return paragraph.join(" ");
}

// `## <version> - <YYYY-MM-DD>` (Keep a Changelog's `## [1.2.0] - 2026-12-20` too), then
// the entry's Markdown until the next `## `.
const ENTRY = /^##\s+\[?([^\]\s]+)\]?\s*[-–—]\s*(\d{4}-\d{2}-\d{2})\s*$/;

export function parseChangelog(markdown) {
  const entries = [];
  let current = null;
  for (const line of String(markdown || "").split("\n")) {
    const m = line.match(ENTRY);
    if (m) {
      current = { version: m[1], date: m[2], body: [] };
      entries.push(current);
      continue;
    }
    if (/^##\s/.test(line)) {
      current = null;
      continue;
    }
    if (current) current.body.push(line);
  }
  return entries.map((e) => ({ version: e.version, date: e.date, body: e.body.join("\n").trim() }));
}
