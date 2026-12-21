// node scripts/check-links.mjs <out-dir>: every internal href and src in the exported pages
// resolves to a file in the export.
import fs from "node:fs";
import path from "node:path";

const out = path.resolve(process.argv[2] || "out");

function htmlFiles(dir) {
  return fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const full = path.join(dir, e.name);
    if (e.isDirectory()) return htmlFiles(full);
    return e.name.endsWith(".html") ? [full] : [];
  });
}

function resolves(url) {
  const clean = decodeURIComponent(url.split(/[?#]/)[0]);
  if (!clean || clean === "/") return fs.existsSync(path.join(out, "index.html"));
  const target = path.join(out, clean);
  if (clean.endsWith("/")) return fs.existsSync(path.join(target, "index.html"));
  return fs.existsSync(target) || fs.existsSync(`${target}.html`) || fs.existsSync(path.join(target, "index.html"));
}

const missing = [];
let checked = 0;
for (const file of htmlFiles(out)) {
  const html = fs.readFileSync(file, "utf8");
  for (const m of html.matchAll(/\s(?:href|src)="(\/[^"]*)"/g)) {
    const url = m[1].replace(/&amp;/g, "&");
    if (url.startsWith("//")) continue;
    checked++;
    if (!resolves(url)) missing.push(`${path.relative(out, file)} -> ${url}`);
  }
}
if (missing.length) {
  console.error(`${missing.length} broken internal links:\n${[...new Set(missing)].join("\n")}`);
  process.exit(1);
}
console.log(`checked ${checked} internal links in ${out}: all resolve`);
