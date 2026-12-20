// Generated inputs of the site build: the official vLLM-SR logos from website/static/img/, the
// decision models' facts from the runtime catalogs (recipes/tools/build.py facts), and every
// combination's config.yaml, which the pages link and CI validates.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { FACTS_FILE, recipesRoot } from "../src/lib/content.js";
import { renderConfigs } from "./render-configs.mjs";

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const img = path.resolve(site, "../../website/static/img");
const brand = path.join(site, "public/brand");

const build = path.join(recipesRoot(), "tools", "build.py");
fs.rmSync(FACTS_FILE, { force: true });
if (fs.existsSync(build)) {
  fs.mkdirSync(path.dirname(FACTS_FILE), { recursive: true });
  execFileSync(process.env.PYTHON || "python3", [build, "facts", "--out", FACTS_FILE], { stdio: "inherit" });
}

const BRAND_FILES = ["vllm-sr-logo.light.png", "vllm-sr-logo.white.png", "vllm-sr-logo.social.png", "vllm-sr-mark.svg", "vllm.png"];
fs.rmSync(brand, { recursive: true, force: true });
fs.mkdirSync(brand, { recursive: true });
for (const file of BRAND_FILES) {
  fs.copyFileSync(path.join(img, file), path.join(brand, file));
}

const index = renderConfigs(path.join(site, "public/configs"));
console.log(`prepared ${BRAND_FILES.length} brand files and ${index.length} configs from ${recipesRoot()}`);
