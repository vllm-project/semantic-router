// Stand-in for recipes/tools/compose.py until it lands on the branch: the same inputs, a
// config.yaml that `vllm-sr config validate` accepts. scripts/render-configs.mjs prefers
// compose.py whenever recipes/tools/compose.py exists.
import yaml from "js-yaml";
import { ROUTER_PORT } from "./router.js";

const ENDPOINTS = {
  anthropic: "https://api.anthropic.com",
  openai: "https://api.openai.com/v1",
  gemini: "https://generativelanguage.googleapis.com/v1beta/openai",
};
const API_FORMATS = { messages: "anthropic", responses: "openai", chat: "openai" };

function providerModel(id, m, keyEnv) {
  const backend = m.provider === "vllm"
    ? { name: id.replace(/\W+/g, "-"), endpoint: `host.docker.internal:${m.port}`, protocol: "http", provider: "vllm" }
    : { name: m.provider, endpoint: ENDPOINTS[m.provider], provider: m.provider, auth: { api_key_env: keyEnv } };
  return { name: id, provider_model_id: m.hfId || id.split("/").pop(), api_format: API_FORMATS[m.protocol] || "openai", backend_refs: [backend] };
}

export function composeConfig(content, { recipe, pack, dm, platform }) {
  const levels = content.taxonomy.levels.filter((l) => recipe.levels.includes(l.id));
  const keyEnv = { anthropic: "ANTHROPIC_API_KEY", openai: "OPENAI_API_KEY", gemini: "GEMINI_API_KEY" };
  const ids = [...new Set(levels.flatMap((l) => pack.levels[l.id] || []))];
  const device = content.taxonomy.platforms.find((p) => p.id === platform)?.device || "cpu";
  const first = (level) => (pack.levels[level] || [])[0];
  return {
    version: "v0.5",
    listeners: [{ name: `http-${ROUTER_PORT}`, address: "0.0.0.0", port: ROUTER_PORT, timeout: "1200s" }],
    global: {
      model_catalog: {
        deployments: { primary: { provider: "model_runtime", artifact: dm.id, device } },
        system: { decision_model: { deployment: "primary" } },
      },
    },
    providers: {
      defaults: { model: first("general") || ids[0] },
      models: ids.map((id) => providerModel(id, { provider: null, ...pack.models[id] }, keyEnv[pack.models[id]?.provider])),
    },
    recipes: [{
      name: recipe.id,
      description: recipe.summary,
      decisions: levels.map((l, i) => ({
        name: l.id,
        description: `${l.title} level.`,
        priority: 100 + i,
        rules: { operator: "AND", conditions: [{ type: "keyword", name: `${l.id}_cue` }] },
        modelRefs: (pack.levels[l.id] || []).map((model) => ({ model })),
        algorithm: { type: "static" },
      })),
      signals: { keywords: levels.map((l) => ({ name: `${l.id}_cue`, operator: "OR", keywords: [`[${l.id}]`] })) },
    }],
    entrypoints: [{ model_names: [recipe.entrypoint, "vllm-sr/auto"], recipe: recipe.id, default: true }],
  };
}

export function composeYaml(content, combo) {
  return yaml.dump(composeConfig(content, combo), { lineWidth: 110, noRefs: true });
}
