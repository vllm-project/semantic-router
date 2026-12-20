// Generated inputs of the site build: the official vLLM-SR logos from website/static/img/
// and every combination's config.yaml, which the pages link and CI validates.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { recipesRoot } from "../src/lib/content.js";
import { renderConfigs } from "./render-configs.mjs";

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const img = path.resolve(site, "../../website/static/img");
const brand = path.join(site, "public/brand");

const BRAND_FILES = ["vllm-sr-logo.light.png", "vllm-sr-logo.white.png", "vllm-sr-logo.social.png", "vllm-sr-mark.svg", "vllm.png"];
fs.rmSync(brand, { recursive: true, force: true });
fs.mkdirSync(brand, { recursive: true });
for (const file of BRAND_FILES) {
  fs.copyFileSync(path.join(img, file), path.join(brand, file));
}

const index = renderConfigs(path.join(site, "public/configs"));
console.log(`prepared ${BRAND_FILES.length} brand files and ${index.length} configs from ${recipesRoot()}`);
