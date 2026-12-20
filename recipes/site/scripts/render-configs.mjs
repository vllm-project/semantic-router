// node scripts/render-configs.mjs <out-dir>: the config.yaml of every selection a recipe page
// offers (recipe x supported style x offered decision model x platform; one config serves every
// harness), under <out-dir>, with index.json listing them. recipes/tools/compose.py composes them
// when it is there; the stand-in in src/lib/compose.js otherwise.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import { byId, loadContent } from "../src/lib/content.js";
import { decisionModelsFor } from "../src/lib/builder-data.js";
import { composeYaml } from "../src/lib/compose.js";
import { configName } from "../src/lib/router.js";

const here = path.dirname(fileURLToPath(import.meta.url));

export function siteMatrix(content) {
  const out = [];
  for (const recipe of content.recipes) {
    for (const packId of recipe.packs.supported) {
      const pack = byId(content.packs, packId);
      if (!pack) continue;
      for (const dm of decisionModelsFor(content, recipe)) {
        for (const platform of content.taxonomy.platforms.map((p) => p.id)) {
          out.push({ recipe, pack, dm, platform,
            path: configName({ recipe: recipe.id, pack: pack.id, dmSlug: dm.slug, platform }).replace(/^\/configs\//, "") });
        }
      }
    }
  }
  return out;
}

export function renderConfigs(outDir, content = loadContent()) {
  fs.rmSync(outDir, { recursive: true, force: true });
  fs.mkdirSync(outDir, { recursive: true });
  const matrix = siteMatrix(content);
  const index = matrix.map((c) => ({ recipe: c.recipe.id, style: c.pack.id, decision_model: c.dm.id, platform: c.platform, path: c.path }));
  if (fs.existsSync(path.join(content.root, "tools", "compose.py"))) {
    execFileSync(process.env.PYTHON || "python3", [path.join(here, "compose_matrix.py"), content.root, outDir], {
      input: JSON.stringify(index), stdio: ["pipe", "inherit", "inherit"], maxBuffer: 64 * 1024 * 1024,
    });
  } else {
    for (const combo of matrix) {
      const file = path.join(outDir, combo.path);
      fs.mkdirSync(path.dirname(file), { recursive: true });
      fs.writeFileSync(file, composeYaml(content, combo));
    }
  }
  fs.writeFileSync(path.join(outDir, "index.json"), JSON.stringify(index, null, 2) + "\n");
  return index;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const out = path.resolve(process.argv[2] || "out-configs");
  const index = renderConfigs(out);
  console.log(`rendered ${index.length} configs into ${out}`);
}
