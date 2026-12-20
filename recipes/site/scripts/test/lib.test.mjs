import test from "node:test";
import assert from "node:assert/strict";
import { configFile, decisionModelFor, fitNote, memoryFit, recipeLink, recipePath, routerSteps, shellQuote } from "../../src/lib/router.js";
import { requestExamples, serveCommand } from "../../src/lib/engine.js";
import { parseChangelog, summaryOf } from "../../src/lib/markdown-meta.js";
import { routerSelection } from "../../src/lib/selection.js";
import { contractOf, harnessOrder, supportOf, testPath } from "../../src/lib/support.js";

const data = {
  recipe: {
    id: "software-engineering", title: "Software Engineering", version: "1.0.0", entrypoint: "vllm-sr/software-engineering",
    levels: ["fast", "general"], packs: ["frontier-api", "open-weights"], defaultPack: "frontier-api",
    defaultDecisionModel: "vllm-sr/d3-turbo", harnesses: ["claude-code", "opencode"],
  },
  packs: {
    "frontier-api": { id: "frontier-api", title: "Frontier API", levels: { fast: ["anthropic/claude-haiku-5.5"], general: [] }, models: { "anthropic/claude-haiku-5.5": { provider: "anthropic" } } },
    "open-weights": { id: "open-weights", title: "Open Weights", levels: {}, models: {} },
  },
  decisionModels: {
    "vllm-sr/d3-turbo": { id: "vllm-sr/d3-turbo", slug: "d3-turbo", platforms: { amd: "verified" }, serving: { amd: { validatedOn: ["mi300x"] } } },
    "vllm-sr/vela3-fast": { id: "vllm-sr/vela3-fast", slug: "vela3-fast", platforms: { cpu: "verified" }, serving: {} },
  },
  hardware: { cpu: { id: "cpu", platform: "cpu" }, mi300x: { id: "mi300x", platform: "amd", perGpuGb: 192 } },
  harnesses: {
    "claude-code": { id: "claude-code", title: "Claude Code", connect: { command: "vllm-sr connect claude-code --check", undo: "vllm-sr connect claude-code --undo" } },
    pi: { id: "pi", title: "Pi", connect: { command: "vllm-sr connect pi --check", then: "pi --provider vllm-sr --model vllm-sr/auto" } },
    opencode: { id: "opencode", title: "OpenCode", manual: { steps: ["Base URL {base_url}, model {model}."] } },
  },
  levels: [{ id: "fast", title: "Fast" }, { id: "general", title: "General" }],
};

test("a recipe link has connect-x's final path and key order", () => {
  const sel = { pack: "open-weights", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code" };
  assert.equal(
    recipeLink("https://recipes.vllm-sr.ai", data, sel),
    "https://recipes.vllm-sr.ai/r/software-engineering?style=open-weights&decision_model=d3-turbo&hardware=mi300x&v=1.0.0&harness=claude-code",
  );
  assert.equal(recipePath("software-engineering"), "/r/software-engineering/");
});

test("the serve and export commands single-quote the link", () => {
  const steps = routerSteps(data, { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code", target: "docker" });
  const serve = steps.docker.find((s) => s.id === "serve").code;
  assert.match(serve, /^vllm-sr serve --recipe 'https:\/\/recipes\.vllm-sr\.ai\/r\/software-engineering\?style=frontier-api&[^']+'$/);
  const exported = steps.kubernetes.find((s) => s.id === "export").code;
  assert.match(exported, /^vllm-sr recipe export '[^']+' --output config\.yaml$/);
  assert.equal(shellQuote("a'b"), "'a'\\''b'");
});

test("connect is one command for harnesses connect supports, settings for the others", () => {
  const sel = { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", target: "docker" };
  const command = routerSteps(data, { ...sel, harness: "claude-code" }).docker.at(-1);
  assert.equal(command.tier, "command");
  assert.equal(command.code, "vllm-sr connect claude-code --check");
  assert.equal(command.undo, "vllm-sr connect claude-code --undo");
  const pi = routerSteps(data, { ...sel, harness: "pi" }).docker.at(-1);
  assert.equal(pi.code, "vllm-sr connect pi --check\npi --provider vllm-sr --model vllm-sr/auto");
  const manual = routerSteps(data, { ...sel, harness: "opencode" }).docker.at(-1);
  assert.equal(manual.tier, "manual");
  assert.deepEqual(manual.steps, ["Base URL http://localhost:8899/v1, model vllm-sr/software-engineering."]);
});

test("no step asks for keys", () => {
  const { docker, kubernetes } = routerSteps(data, { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code" });
  for (const step of [...docker, ...kubernetes]) assert.doesNotMatch(step.code || "", /export \w+_API_KEY/);
});

test("the download is the recipe's defaults; any other selection comes from recipe export", () => {
  assert.equal(configFile("software-engineering"), "/configs/software-engineering.yaml");
  const steps = routerSteps(data, { pack: "open-weights", dm: "vllm-sr/vela3-fast", hw: "cpu", harness: "opencode", target: "kubernetes" });
  assert.match(steps.kubernetes.find((s) => s.id === "export").code, /style=open-weights&decision_model=vela3-fast&hardware=cpu/);
});

test("a decision model must fit one GPU of the node; a large one on a CPU host is flagged", () => {
  const big = { id: "vllm-sr/d3", memoryGib: 72 };
  const small = { id: "vllm-sr/vela3-fast", memoryGib: 12 };
  assert.deepEqual(memoryFit(big, { platform: "amd", perGpuGb: 192, displayName: "MI300X" }).ok, true);
  assert.equal(memoryFit(big, { platform: "nvidia", perGpuGb: 48, displayName: "L40S" }).ok, false);
  assert.equal(memoryFit(big, { platform: "cpu" }).warn, true);
  assert.equal(memoryFit(small, { platform: "cpu" }).warn, false);
  assert.match(fitNote(big, { platform: "nvidia", perGpuGb: 48, displayName: "L40S" }), /more than one L40S GPU has/);
});

test("new hardware moves the selection to a decision model that fits it", () => {
  const sized = {
    ...data,
    decisionModels: {
      "vllm-sr/d3-turbo": { id: "vllm-sr/d3-turbo", slug: "d3-turbo", memoryGib: 72, platforms: { cpu: "verified", amd: "verified" } },
      "vllm-sr/d3-mini": { id: "vllm-sr/d3-mini", slug: "d3-mini", memoryGib: 16, platforms: { cpu: "verified" } },
      "vllm-sr/vela3-fast": { id: "vllm-sr/vela3-fast", slug: "vela3-fast", memoryGib: 12, platforms: { cpu: "verified" } },
    },
  };
  assert.equal(decisionModelFor(sized, "mi300x"), "vllm-sr/d3-turbo");
  assert.equal(decisionModelFor(sized, "cpu"), "vllm-sr/d3-mini");
  const withDefaults = { ...sized, recipe: { ...sized.recipe, decisionModelDefaults: { cpu: "vllm-sr/vela3-fast", gpu: "vllm-sr/d3-turbo" } } };
  assert.equal(decisionModelFor(withDefaults, "cpu"), "vllm-sr/vela3-fast");
  assert.equal(routerSelection(sized, { decision_model: "d3-turbo" }).hw, "mi300x");
});

test("a page opens on the link's keys, else the recipe's defaults on verified hardware", () => {
  assert.deepEqual(routerSelection(data, {}), { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code", target: "docker" });
  assert.equal(routerSelection(data, { style: "open-weights" }).pack, "open-weights");
  assert.equal(routerSelection(data, { decision_model: "vela3-fast" }).hw, "cpu");
  assert.deepEqual(routerSelection(data, { style: "nope", decision_model: "nope", hardware: "nope" }), routerSelection(data, {}));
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

test("parameters print as the docs' model pages print them", async () => {
  const { formatParameters } = await import("../../src/lib/content.js");
  assert.equal(formatParameters(26086635760), "26.1B");
  assert.equal(formatParameters(8390000000), "8.39B");
  assert.equal(formatParameters(595000000), "0.595B");
  assert.equal(formatParameters(153000000), "0.153B");
  assert.equal(formatParameters("8.39B"), "8.39B");
});

const contract = contractOf({
  support_layers: [{ id: "connect", title: "Connect" }, { id: "recognition", title: "Recognition" }],
  support_checks: [
    { id: "connect", layer: "connect", title: "One-command connect" },
    { id: "identity", layer: "recognition", title: "Harness identity" },
    { id: "subagents", layer: "recognition", title: "Subagents" },
  ],
});

test("a harness is Supported with every applicable check done, Preview once it connects and is identified", () => {
  const level = (checks) => supportOf({ checks }, contract).level;
  assert.equal(level({ connect: { status: "done" }, identity: { status: "done" }, subagents: { status: "not-applicable" } }), "supported");
  assert.equal(level({ connect: { status: "done" }, identity: { status: "done" } }), "preview");
  assert.equal(level({ connect: { status: "done" }, identity: { status: "open" }, subagents: { status: "done" } }), null);
  assert.equal(supportOf(null, contract).level, null);
  assert.equal(supportOf({ checks: { connect: { status: "done" } } }, contractOf({})).level, null);
});

test("an undeclared or unknown status is open; not applicable leaves the count", () => {
  const s = supportOf({ checks: { connect: { status: "done", evidence: { test: "t.py::x" } }, identity: { status: "yes" }, subagents: { status: "not-applicable" } } }, contract);
  assert.deepEqual(s.checks.map((c) => c.status), ["done", "open", "not-applicable"]);
  assert.deepEqual([s.done, s.applicable], [1, 2]);
  assert.deepEqual(s.checks[1].evidence, { test: null, docs: null, versions: [] });
  assert.deepEqual(contract.checks.map((c) => c.number), [1, 2, 3]);
});

test("harnesses follow the taxonomy's Router order, then their titles", () => {
  const list = [
    { title: "Pi", routerId: null }, { title: "Codex", routerId: "codex" },
    { title: "Antigravity", routerId: null }, { title: "Claude Code", routerId: "claude_code" },
  ];
  assert.deepEqual(list.sort(harnessOrder(["claude_code", "codex"])).map((h) => h.title), ["Claude Code", "Codex", "Antigravity", "Pi"]);
});

test("a test id that names a file links to it", () => {
  assert.equal(testPath("src/vllm-sr/tests/test_connect.py::test_claude_code"), "src/vllm-sr/tests/test_connect.py");
  assert.equal(testPath("src/semantic-router/pkg/agent/harness_test.go"), "src/semantic-router/pkg/agent/harness_test.go");
  assert.equal(testPath("make recipes-test"), null);
});

test("the connect step carries the harness's level, and goes away without a listed harness", () => {
  const listed = { ...data, harnesses: { ...data.harnesses, "claude-code": { ...data.harnesses["claude-code"], level: "preview", done: 8, applicable: 11 } } };
  const sel = { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code", target: "docker" };
  assert.deepEqual(routerSteps(listed, sel).docker.at(-1).support, { harness: "claude-code", title: "Claude Code", level: "preview", done: 8, applicable: 11 });
  const none = routerSteps({ ...data, harnesses: {} }, { ...sel, harness: undefined });
  assert.deepEqual(none.docker.map((s) => s.id), ["install", "serve", "dashboard"]);
  assert.deepEqual(none.kubernetes.map((s) => s.id), ["install", "export", "deploy"]);
});

test("the changelog and the model card summary come out of the Markdown", () => {
  const md = "# Changelog\n\n## 1.1.0 - 2026-12-21\n\n- B\n\n## [1.0.0] - 2026-12-20\n\n- A\n";
  assert.deepEqual(parseChangelog(md), [
    { version: "1.1.0", date: "2026-12-21", body: "- B" },
    { version: "1.0.0", date: "2026-12-20", body: "- A" },
  ]);
  assert.equal(summaryOf("# Title\n\nFirst line\nsecond line.\n\n## Next\n\nMore."), "First line second line.");
});
