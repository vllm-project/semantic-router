// Generated inputs of the site build: the official vLLM-SR logos from website/static/img/, the
// decision models' facts from the runtime catalogs (recipes/tools/build.py facts), connect's
// matrix, and each recipe's config with its defaults, which the pages offer as a download.
import fs from "node:fs";
import path from "node:path";
import { execFileSync, spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { FACTS_FILE, MATRIX_FILE, loadContent, recipesRoot } from "../src/lib/content.js";
import { renderConfigs } from "./render-configs.mjs";

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const img = path.resolve(site, "../../website/static/img");
const brand = path.join(site, "public/brand");

const python = process.env.PYTHON || "python3";
const tools = path.join(recipesRoot(), "tools");
fs.mkdirSync(path.dirname(FACTS_FILE), { recursive: true });
fs.rmSync(FACTS_FILE, { force: true });
if (fs.existsSync(path.join(tools, "build.py"))) {
  execFileSync(python, [path.join(tools, "build.py"), "facts", "--out", FACTS_FILE], { stdio: "inherit" });
}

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

// A static export can't have a harness page route with no pages.
if (loadContent().harnesses.length === 0) {
  console.error("no harness in recipes/harnesses reaches Preview: the site lists only Supported and Preview harnesses, and needs one");
  process.exit(1);
}

const BRAND_FILES = ["vllm-sr-logo.light.png", "vllm-sr-logo.white.png", "vllm-sr-logo.social.png", "vllm-sr-mark.svg", "vllm.png"];
fs.rmSync(brand, { recursive: true, force: true });
fs.mkdirSync(brand, { recursive: true });
for (const file of BRAND_FILES) {
  fs.copyFileSync(path.join(img, file), path.join(brand, file));
}

const index = renderConfigs(path.join(site, "public/configs"), { defaultsOnly: true });
console.log(`prepared ${BRAND_FILES.length} brand files and ${index.length} default configs from ${recipesRoot()}`);
