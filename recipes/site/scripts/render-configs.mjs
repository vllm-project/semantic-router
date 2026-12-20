// node scripts/render-configs.mjs <out-dir>: the config.yaml of every selection a recipe page
// offers (recipe x validated pack x validated decision model x platform, and x harness where the
// pack binds that harness's own models), under <out-dir>, with index.json listing them.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { pathToFileURL } from "node:url";
import { byId, loadContent } from "../src/lib/content.js";
import { composeYaml } from "../src/lib/compose.js";
import { configName } from "../src/lib/router.js";

export function siteMatrix(content) {
  const out = [];
  for (const recipe of content.recipes) {
    for (const packId of recipe.packs.validated) {
      const pack = byId(content.packs, packId);
      if (!pack) continue;
      const harnesses = [null, ...pack.harnessVariants.filter((h) => recipe.harnesses.includes(h))];
      for (const dmId of recipe.decisionModel.validated) {
        const dm = byId(content.decisionModels, dmId);
        if (!dm) continue;
        for (const platform of content.taxonomy.platforms.map((p) => p.id)) {
          for (const harness of harnesses) {
            out.push({ recipe, pack, dm, platform, harness,
              path: configName({ recipe: recipe.id, pack: pack.id, dmSlug: dm.slug, platform, harness }).replace(/^\/configs\//, "") });
          }
        }
      }
    }
  }
  return out;
}

function compose(content, combo) {
  const tool = path.join(content.root, "tools", "compose.py");
  if (!fs.existsSync(tool)) return composeYaml(content, combo);
  const args = [tool, combo.recipe.id, "--pack", combo.pack.id, "--decision-model", combo.dm.id, "--platform", combo.platform];
  if (combo.harness) args.push("--harness", combo.harness);
  return execFileSync(process.env.PYTHON || "python3", args, { encoding: "utf8", maxBuffer: 64 * 1024 * 1024 });
}

export function renderConfigs(outDir, content = loadContent()) {
  fs.rmSync(outDir, { recursive: true, force: true });
  const index = [];
  for (const combo of siteMatrix(content)) {
    const file = path.join(outDir, combo.path);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, compose(content, combo));
    index.push({
      recipe: combo.recipe.id, pack: combo.pack.id, decision_model: combo.dm.id,
      platform: combo.platform, harness: combo.harness, path: combo.path,
    });
  }
  fs.writeFileSync(path.join(outDir, "index.json"), JSON.stringify(index, null, 2) + "\n");
  return index;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const out = path.resolve(process.argv[2] || "out-configs");
  const index = renderConfigs(out);
  console.log(`rendered ${index.length} configs into ${out}`);
}
