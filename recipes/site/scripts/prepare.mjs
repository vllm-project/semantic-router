// Generated inputs of the site build: the official vLLM-SR logos from website/static/img/,
// recipes/tools/build.py index (the decision models' facts from the runtime catalogs and each
// harness's support level), compose.py's setup() for every recipe and style, connect's matrix,
// the decision-model providers' logos, the redirects from a recipe's old ids, and each recipe's
// config with its defaults, which the pages offer as a download.
import fs from "node:fs";
import path from "node:path";
import { execFileSync, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { INDEX_FILE, MATRIX_FILE, SETUPS_FILE, loadContent, recipesRoot } from "../src/lib/content.js";
import { renderConfigs } from "./render-configs.mjs";

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const img = path.resolve(site, "../../website/static/img");
const brand = path.join(site, "public/brand");

const python = process.env.PYTHON || "python3";
const tools = path.join(recipesRoot(), "tools");
fs.mkdirSync(path.dirname(INDEX_FILE), { recursive: true });
fs.rmSync(INDEX_FILE, { force: true });
execFileSync(python, [path.join(tools, "build.py"), "index", "--out", INDEX_FILE], { stdio: "inherit" });

fs.writeFileSync(SETUPS_FILE, execFileSync(python, [path.join(site, "scripts/recipe_setups.py"), recipesRoot()], { maxBuffer: 64 * 1024 * 1024 }));

// connect's Router check for every recipe, style and harness: the site calls a harness verified
// only where its cell has no finding, and claims nothing when the matrix can't run here.
fs.rmSync(MATRIX_FILE, { force: true });
if (fs.existsSync(path.join(tools, "connect_matrix.py"))) {
  const run = spawnSync(python, [path.join(tools, "connect_matrix.py"), "--json"], { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
  let cells = null;
  try {
    cells = JSON.parse(run.stdout).cells;
  } catch {}
  if (Array.isArray(cells)) {
    fs.writeFileSync(MATRIX_FILE, JSON.stringify(cells));
    console.log(`connect matrix: ${cells.filter((c) => !c.findings.length).length} of ${cells.length} cells clean`);
  } else {
    const why = (run.stderr || run.error?.message || "").trim().split("\n").at(-1) || "no cells in its output";
    console.warn(`connect matrix not used (${why}); no harness is shown as verified`);
  }
}

const content = loadContent();
// A static export can't have a harness page route with no pages.
if (content.harnesses.length === 0) {
  console.error("no harness in recipes/harnesses reaches Preview: the site lists only Supported and Preview harnesses, and needs one");
  process.exit(1);
}

const BRAND_FILES = ["vllm-sr-logo.light.png", "vllm-sr-logo.white.png", "vllm-sr-logo.social.png", "vllm-sr-mark.svg", "vllm.png"];
fs.rmSync(brand, { recursive: true, force: true });
fs.mkdirSync(brand, { recursive: true });
for (const file of BRAND_FILES) {
  fs.copyFileSync(path.join(img, file), path.join(brand, file));
}

// Each decision-model provider's logo, named in its provider block by a path in the repository.
const providers = path.join(site, "public/providers");
fs.rmSync(providers, { recursive: true, force: true });
fs.mkdirSync(providers, { recursive: true });
for (const p of content.providers) {
  if (!p.logo || /^https?:\/\//.test(p.logo)) continue;
  const from = path.resolve(recipesRoot(), "..", p.logo);
  if (!fs.existsSync(from)) {
    console.error(`provider ${p.id}: logo ${p.logo} not found`);
    process.exit(1);
  }
  fs.copyFileSync(from, path.join(site, "public", p.logoUrl));
}

// A recipe's old ids: Netlify answers their links with a 301 to the recipe's page, keeping the
// query, and their config download with the new one; the page at the old path does the same on
// any static server.
const redirects = content.recipes.flatMap((r) => r.aliases.flatMap((a) => [
  `/r/${a} /r/${r.id}/ 301!`,
  `/r/${a}/* /r/${r.id}/ 301!`,
  `/configs/${a}.yaml /configs/${r.id}.yaml 301!`,
]));
fs.writeFileSync(path.join(site, "public/_redirects"), redirects.length ? `${redirects.join("\n")}\n` : "");

const index = renderConfigs(path.join(site, "public/configs"), { defaultsOnly: true });
console.log(`prepared ${BRAND_FILES.length} brand files, ${content.providers.length} provider logos, ${redirects.length} redirects and ${index.length} default configs from ${recipesRoot()}`);
