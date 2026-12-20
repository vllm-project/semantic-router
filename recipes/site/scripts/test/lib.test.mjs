import test from "node:test";
import assert from "node:assert/strict";
import { configFile, recipeLink, recipePath, routerSteps, shellQuote } from "../../src/lib/router.js";
import { requestExamples, serveCommand } from "../../src/lib/engine.js";
import { parseChangelog, summaryOf } from "../../src/lib/markdown-meta.js";
import { routerSelection } from "../../src/lib/selection.js";

const data = {
  recipe: {
    id: "software-engineering", title: "Software Engineering", version: "1.0.0", entrypoint: "vllm-sr/software-engineering",
    levels: ["fast", "general"], packs: ["frontier-api", "open-weights"], defaultPack: "frontier-api",
    defaultDecisionModel: "vllm-sr/d3-turbo", harnesses: ["claude-code", "opencode"],
  },
  packs: {
    "frontier-api": { id: "frontier-api", title: "Frontier API", harnessVariants: ["codex"], levels: { fast: ["anthropic/claude-haiku-5.5"], general: [] }, models: { "anthropic/claude-haiku-5.5": { provider: "anthropic" } } },
    "open-weights": { id: "open-weights", title: "Open Weights", harnessVariants: [], levels: {}, models: {} },
  },
  decisionModels: {
    "vllm-sr/d3-turbo": { id: "vllm-sr/d3-turbo", slug: "d3-turbo", platforms: { amd: "verified" }, serving: { amd: { validatedOn: ["mi300x"] } } },
    "vllm-sr/vela3-fast": { id: "vllm-sr/vela3-fast", slug: "vela3-fast", platforms: { cpu: "verified" }, serving: {} },
  },
  hardware: { cpu: { id: "cpu", platform: "cpu" }, mi300x: { id: "mi300x", platform: "amd", perGpuGb: 192 } },
  harnesses: {
    "claude-code": { id: "claude-code", title: "Claude Code", connect: { command: "vllm-sr connect claude-code", check: "vllm-sr connect claude-code --check" } },
    opencode: { id: "opencode", title: "OpenCode", manual: { steps: ["Base URL {base_url}, model {model}."] } },
  },
  levels: [{ id: "fast", title: "Fast" }, { id: "general", title: "General" }],
};

test("a recipe link has connect-x's path and key order", () => {
  const sel = { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code" };
  assert.equal(
    recipeLink("https://recipes.vllm-sr.ai", data, sel),
    "https://recipes.vllm-sr.ai/r/software-engineering/frontier-api?decision_model=d3-turbo&hardware=mi300x&harness=claude-code&v=1.0.0",
  );
  assert.equal(recipePath("software-engineering", "open-weights"), "/r/software-engineering/open-weights/");
});

test("the serve command single-quotes the link", () => {
  const steps = routerSteps(data, { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code", target: "docker" });
  const serve = steps.docker.find((s) => s.id === "serve").code;
  assert.match(serve, /^vllm-sr serve --recipe 'https:\/\/recipes\.vllm-sr\.ai\/r\/software-engineering\/frontier-api\?[^']+&v=1\.0\.0'$/);
  assert.equal(shellQuote("a'b"), "'a'\\''b'");
});

test("connect is one command for harnesses connect supports, settings for the others", () => {
  const sel = { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", target: "docker" };
  const command = routerSteps(data, { ...sel, harness: "claude-code" }).docker.at(-1);
  assert.equal(command.tier, "command");
  assert.equal(command.code, "vllm-sr connect claude-code --check");
  const manual = routerSteps(data, { ...sel, harness: "opencode" }).docker.at(-1);
  assert.equal(manual.tier, "manual");
  assert.deepEqual(manual.steps, ["Base URL http://localhost:8899/v1, model vllm-sr/software-engineering."]);
});

test("no step asks for keys", () => {
  const { docker, kubernetes } = routerSteps(data, { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code" });
  for (const step of [...docker, ...kubernetes]) assert.doesNotMatch(step.code || "", /export \w+_API_KEY/);
});

test("the config file follows the selection, and the harness only where the pack binds it", () => {
  const sel = { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code" };
  assert.equal(configFile(data, sel), "/configs/software-engineering/frontier-api/d3-turbo/amd.yaml");
  assert.equal(configFile(data, { ...sel, harness: "codex" }), "/configs/software-engineering/frontier-api/d3-turbo/amd--codex.yaml");
  assert.equal(configFile(data, { ...sel, hw: "cpu" }), "/configs/software-engineering/frontier-api/d3-turbo/cpu.yaml");
});

test("a page opens on the recipe's defaults and on hardware its decision model is verified on", () => {
  assert.deepEqual(routerSelection(data, {}, null), { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code", target: "docker" });
  assert.equal(routerSelection(data, { decision_model: "vela3-fast" }).hw, "cpu");
  assert.equal(routerSelection(data, { decision_model: "nope", hardware: "nope" }).dm, "vllm-sr/d3-turbo");
});

test("Engine mode serves with the platform's flags, replicas and target", () => {
  const dm = { id: "vllm-sr/d3-lite", serving: { amd: { args: ["--platform", "rocm"], replicasFlag: "-dp" }, cpu: { args: ["--platform", "cpu"] } } };
  assert.equal(serveCommand(dm, "amd"), "vllm-sr serve vllm-sr/d3-lite -e --platform rocm --device-ids 0");
  assert.equal(serveCommand(dm, "amd", { replicas: 2 }), "vllm-sr serve vllm-sr/d3-lite -e --platform rocm -dp 2 --device-ids 0,1");
  assert.equal(serveCommand(dm, "cpu"), "vllm-sr serve vllm-sr/d3-lite -e --platform cpu");
  assert.equal(serveCommand(dm, "amd", { target: "kubernetes", replicas: 2 }), "vllm-sr serve vllm-sr/d3-lite -e --platform rocm --target kubernetes --namespace vllm-sr -dp 2");
});

test("the request examples carry the same body", () => {
  const set = { request: { state: "It's 'quoted'", questions: { ok: { type: "noul", instructions: "Fine?" } } } };
  const ex = requestExamples({ id: "vllm-sr/vela3-fast" }, set);
  const curlBody = ex.curl.match(/-d '([\s\S]*)'$/)[1].replace(/'\\''/g, "'");
  assert.deepEqual(JSON.parse(curlBody), { model: "vllm-sr/vela3-fast", ...set.request });
  assert.match(ex.python, /"model": "vllm-sr\/vela3-fast"/);
  assert.match(ex.typescript, /JSON\.stringify\(\{/);
});

test("the changelog and the model card summary come out of the Markdown", () => {
  const md = "# Changelog\n\n## 1.1.0 - 2026-12-21\n\n- B\n\n## [1.0.0] - 2026-12-20\n\n- A\n";
  assert.deepEqual(parseChangelog(md), [
    { version: "1.1.0", date: "2026-12-21", body: "- B" },
    { version: "1.0.0", date: "2026-12-20", body: "- A" },
  ]);
  assert.equal(summaryOf("# Title\n\nFirst line\nsecond line.\n\n## Next\n\nMore."), "First line second line.");
});
