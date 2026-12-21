// node scripts/render-configs.mjs <out-dir> [--defaults-only]: every recipe's config with its
// defaults (<recipe>.yaml, the site's downloads) and, unless --defaults-only, the config of every
// selection a recipe page offers (recipe x supported style x offered decision model, validated or
// not, x platform; one config serves every harness), each composed by recipes/tools/compose.py,
// with index.json listing them. CI validates the whole matrix; the site ships only the defaults.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import { byId, loadContent } from "../src/lib/content.js";
import { decisionModelsFor } from "../src/lib/builder-data.js";
import { matrixPath } from "../src/lib/router.js";

const here = path.dirname(fileURLToPath(import.meta.url));

export function siteMatrix(content, { defaultsOnly = false } = {}) {
  const out = content.recipes.map((recipe) => ({ recipe: recipe.id, style: null, decision_model: null, platform: null, path: `${recipe.id}.yaml` }));
  if (defaultsOnly) return out;
  for (const recipe of content.recipes) {
    for (const packId of recipe.packs.supported) {
      if (!byId(content.packs, packId)) continue;
      for (const dm of decisionModelsFor(content, recipe).all) {
        for (const platform of content.taxonomy.platforms.map((p) => p.id)) {
          out.push({ recipe: recipe.id, style: packId, decision_model: dm.id, platform,
            path: matrixPath({ recipe: recipe.id, pack: packId, dmSlug: dm.slug, platform }) });
        }
      }
    }
  }
  return out;
}

export function renderConfigs(outDir, { content = loadContent(), defaultsOnly = false } = {}) {
  fs.rmSync(outDir, { recursive: true, force: true });
  fs.mkdirSync(outDir, { recursive: true });
  const index = siteMatrix(content, { defaultsOnly });
  execFileSync(process.env.PYTHON || "python3", [path.join(here, "compose_matrix.py"), content.root, outDir], {
    input: JSON.stringify(index), stdio: ["pipe", "inherit", "inherit"], maxBuffer: 64 * 1024 * 1024,
  });
  fs.writeFileSync(path.join(outDir, "index.json"), JSON.stringify(index, null, 2) + "\n");
  return index;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const out = path.resolve(process.argv[2] || "out-configs");
  const index = renderConfigs(out, { defaultsOnly: process.argv.includes("--defaults-only") });
  console.log(`rendered ${index.length} configs into ${out}`);
}
