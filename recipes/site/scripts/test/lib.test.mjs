import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { configFile, decisionModelFor, eligibleDecisionModels, fitNote, memoryFit, recipeLink, recipePath, routerSteps, shellQuote } from "../../src/lib/router.js";
import { engineSteps, exampleRequest, kubernetesConfig, portForwardCommand, requestExamples, serveCommand } from "../../src/lib/engine.js";
import { formatQuery, namedFormat, withFormat } from "../../src/lib/formats.js";
import { parseChangelog, summaryOf } from "../../src/lib/markdown-meta.js";
import { engineSelection, fitReplicas, routerSelection } from "../../src/lib/selection.js";
import { contractOf, harnessOrder, supportOf, testPath } from "../../src/lib/support.js";
import { byBrand, hardwareOption, hardwareState, runsOn } from "../../src/lib/hardware.js";
import { groupOf, ruleText } from "../../src/lib/rules.js";
import { GEOMETRY, layoutMap, mapModel, stepText } from "../../src/lib/diagram.js";
import { bandBody, bandCenter, bandLine, bandStops } from "../../src/lib/band.js";
import { endsOf, firstClause, sessionOf } from "../../src/lib/session.js";
import { search } from "../../src/lib/search.js";
import { modelLogo, modelTitle } from "../../src/lib/logos.js";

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
    "vllm-sr/vela3-fast": { id: "vllm-sr/vela3-fast", slug: "vela3-fast", platforms: { cpu: "verified" }, serving: { cpu: {} } },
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
  const connect = (harness) => routerSteps(data, { ...sel, harness }).docker.find((s) => s.id === "connect");
  const command = connect("claude-code");
  assert.equal(command.tier, "command");
  assert.equal(command.code, "vllm-sr connect claude-code --check");
  assert.equal(command.undo, "vllm-sr connect claude-code --undo");
  const pi = connect("pi");
  assert.equal(pi.code, "vllm-sr connect pi --check\npi --provider vllm-sr --model vllm-sr/auto");
  const manual = connect("opencode");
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

test("a decision model must fit one GPU of the node; any fits a CPU host's memory", () => {
  const big = { id: "vllm-sr/d3", memoryGib: 72 };
  const small = { id: "vllm-sr/vela3-fast", memoryGib: 12 };
  assert.deepEqual(memoryFit(big, { platform: "amd", perGpuGb: 192, displayName: "MI300X" }).ok, true);
  assert.equal(memoryFit(big, { platform: "nvidia", perGpuGb: 48, displayName: "L40S" }).ok, false);
  assert.equal(memoryFit(big, { platform: "cpu" }).ok, true);
  assert.equal(fitNote(small, { platform: "cpu" }), "Needs 12 GiB of memory on the CPU host.");
  assert.match(fitNote(big, { platform: "nvidia", perGpuGb: 48, displayName: "L40S" }), /more than one L40S GPU has/);
});

test("new hardware moves the selection to a decision model that fits it", () => {
  const sized = {
    ...data,
    decisionModels: {
      "vllm-sr/d3-turbo": { id: "vllm-sr/d3-turbo", slug: "d3-turbo", memoryGib: 72, platforms: { cpu: "verified", amd: "verified" }, serving: { cpu: {}, amd: {} } },
      "vllm-sr/d3-mini": { id: "vllm-sr/d3-mini", slug: "d3-mini", memoryGib: 16, platforms: { cpu: "verified" }, serving: { cpu: {} } },
      "vllm-sr/vela3-fast": { id: "vllm-sr/vela3-fast", slug: "vela3-fast", memoryGib: 12, platforms: { cpu: "verified" }, serving: { cpu: {} } },
    },
  };
  assert.equal(decisionModelFor(sized, "mi300x"), "vllm-sr/d3-turbo");
  assert.equal(decisionModelFor(sized, "cpu"), "vllm-sr/d3-mini");
  const withDefaults = { ...sized, recipe: { ...sized.recipe, decisionModelDefaults: { cpu: "vllm-sr/vela3-fast", gpu: "vllm-sr/d3-turbo" } } };
  assert.equal(decisionModelFor(withDefaults, "cpu"), "vllm-sr/vela3-fast");
  assert.equal(routerSelection(sized, { decision_model: "d3-turbo" }).hw, "mi300x");
});

test("links, hardware changes and commands use only models the picker offers", () => {
  const amd = {
    id: "test/amd", slug: "amd", title: "AMD only", memoryGib: 32, platforms: { amd: "verified" },
    serving: { amd: { validatedOn: ["mi300x"] } }, testedOn: ["mi300x"],
  };
  const gpu = { id: "test/gpu", slug: "gpu", memoryGib: 16, serving: { nvidia: {}, amd: {} } };
  const fixture = {
    ...data,
    recipe: { ...data.recipe, defaultDecisionModel: amd.id, decisionModelDefaults: { gpu: amd.id } },
    hardware: {
      ...data.hardware,
      h100: { id: "h100", platform: "nvidia", perGpuGb: 80 },
      mi350x: { id: "mi350x", platform: "amd", perGpuGb: 288 },
    },
    decisionModels: { [amd.id]: amd, [gpu.id]: gpu },
  };
  assert.equal(memoryFit(amd, fixture.hardware.h100).ok, true);
  assert.deepEqual(eligibleDecisionModels(fixture, "h100"), [gpu]);
  const opened = routerSelection(fixture, { decision_model: amd.slug, hardware: "h100" });
  assert.equal(opened.switchedFrom, amd.id);
  assert.equal(opened.dm, gpu.id);
  assert.equal(decisionModelFor(fixture, "h100", amd.id), opened.dm);
  const steps = routerSteps(fixture, opened);
  for (const text of [steps.link, steps.docker.find((s) => s.id === "serve").code, steps.kubernetes.find((s) => s.id === "export").code]) {
    assert.match(text, /decision_model=gpu&hardware=h100/);
  }

  // Preserve explicit choices on both verified and unverified hardware, even over a default.
  assert.equal(hardwareState(amd, fixture.hardware.mi350x).state, "unverified");
  for (const hardware of ["mi300x", "mi350x"]) {
    assert.equal(routerSelection(fixture, { decision_model: amd.slug, hardware }).dm, amd.id);
    assert.equal(decisionModelFor(fixture, hardware, gpu.id), gpu.id);
  }

  const empty = routerSelection(fixture, { decision_model: amd.slug, hardware: "cpu" });
  assert.equal(empty.dm, null);
  assert.equal(routerSteps(fixture, empty), null);
  assert.equal(decisionModelFor(fixture, "mi300x", empty.dm), amd.id);
});

test("a page opens on the link's keys, else the recipe's defaults on verified hardware", () => {
  assert.deepEqual(routerSelection(data, {}), { pack: "frontier-api", dm: "vllm-sr/d3-turbo", hw: "mi300x", harness: "claude-code", target: "docker" });
  assert.equal(routerSelection(data, { style: "open-weights" }).pack, "open-weights");
  assert.equal(routerSelection(data, { decision_model: "vela3-fast" }).hw, "cpu");
  // A link to a model without a build for its hardware opens on one that runs there.
  assert.equal(routerSelection(data, { decision_model: "d3-turbo", hardware: "cpu" }).dm, "vllm-sr/vela3-fast");
  assert.deepEqual(routerSelection(data, { style: "nope", decision_model: "nope", hardware: "nope" }), routerSelection(data, {}));
});

test("Engine mode serves with the platform's flags, replicas and target", () => {
  const dm = { id: "vllm-sr/d3-lite", title: "d3-lite", serving: { amd: { args: ["--platform", "rocm"], replicasFlag: "-dp" }, cpu: { args: ["--platform", "cpu"] } } };
  assert.equal(serveCommand(dm, "amd"), "vllm-sr serve vllm-sr/d3-lite -e --platform rocm --device-ids 0");
  assert.equal(serveCommand(dm, "amd", { replicas: 2 }), "vllm-sr serve vllm-sr/d3-lite -e --platform rocm -dp 2 --device-ids 0,1");
  assert.equal(serveCommand(dm, "cpu"), "vllm-sr serve vllm-sr/d3-lite -e --platform cpu");
  assert.equal(
    serveCommand(dm, "amd", { target: "kubernetes", replicas: 2 }),
    "vllm-sr serve vllm-sr/d3-lite -e --platform rocm --target kubernetes --config config.yaml --namespace vllm-sr -dp 2",
  );
  assert.equal(
    serveCommand(dm, "amd", { target: "kubernetes", replicas: 1 }),
    "vllm-sr serve vllm-sr/d3-lite -e --platform rocm --target kubernetes --config config.yaml --namespace vllm-sr",
  );

  // Docker keeps the config-free start; Kubernetes adds config creation and Service port-forwarding before readiness.
  const dockerSteps = engineSteps(dm, "amd", { target: "docker", replicas: 1 });
  assert.deepEqual(dockerSteps.map((s) => s.id), ["serve", "ready"]);
  assert.doesNotMatch(dockerSteps[0].code, /--config/);

  const k8sSteps = engineSteps(dm, "amd", { target: "kubernetes", replicas: 2 });
  assert.deepEqual(k8sSteps.map((s) => s.id), ["config", "serve", "access", "ready"]);
  const [configStep, serveStep, accessStep, readyStep] = k8sSteps;
  assert.equal(configStep.code, kubernetesConfig(dm));
  assert.match(configStep.code, /^cat <<'EOF' > config\.yaml\n/);
  assert.match(configStep.code, /version: v0\.5/);
  assert.match(configStep.code, /port: 8899/);
  assert.match(configStep.code, /systemone:\n\s+models:\n\s+- vllm-sr\/d3-lite/);
  assert.match(configStep.code, /router:\n\s+enabled: false/);
  assert.doesNotMatch(configStep.code, /\bsetup:/);
  assert.equal(serveStep.code, "vllm-sr serve vllm-sr/d3-lite -e --platform rocm --target kubernetes --config config.yaml --namespace vllm-sr -dp 2");
  assert.equal(accessStep.code, portForwardCommand());
  assert.equal(accessStep.code, "kubectl port-forward -n vllm-sr svc/semantic-router 8899:8899");
  assert.equal(readyStep.code, "curl -s http://localhost:8899/v1/systemone/models");
});

test("the request examples carry the same body", () => {
  const dm = { id: "vllm-sr/vela3-fast", questionTypes: ["choice", "noul", "span"] };
  const ex = requestExamples(dm);
  const curlBody = ex.curl.match(/-d '([\s\S]*)'$/)[1].replace(/'\\''/g, "'");
  assert.deepEqual(JSON.parse(curlBody), { model: "vllm-sr/vela3-fast", ...exampleRequest(dm) });
  assert.match(ex.python, /"model": "vllm-sr\/vela3-fast"/);
  assert.match(ex.typescript, /JSON\.stringify\(\{/);
});

test("the example asks one question of each kind the model answers", () => {
  const asked = (questionTypes, apiQuestionTypes) => Object.values(exampleRequest({ questionTypes, apiQuestionTypes }).questions).map((q) => q.type);
  assert.deepEqual(asked(["choice", "noul"]), ["choice", "noul"]);
  assert.deepEqual(asked(["choice", "noul", "score"]), ["choice", "noul", "score"]);
  assert.deepEqual(asked(["choice", "noul", "span"]), ["choice", "noul", "span"]);
  assert.deepEqual(asked(["choice", "noul", "score", "set"], ["verify", "extract", "box"]), ["choice", "noul", "score", "extract"]);
});

const formatted = {
  title: "MOBIUS-1 Flash", serving: { amd: { args: ["--platform", "rocm"], replicasFlag: "-dp", validatedOn: ["mi325x"] } },
  questionTypes: ["choice"],
  formats: [
    { id: "bf16", label: "BF16", modelId: "vllm-sr/mobius-1-flash", memoryGib: 24, revision: "aaa", platforms: { amd: "verified" }, testedOn: ["mi325x"] },
    { id: "fp8", label: "FP8", modelId: "vllm-sr/mobius-1-flash-FP8", memoryGib: 16, revision: "bbb", platforms: { amd: "verified" }, testedOn: [] },
    { id: "int4", label: "INT4", modelId: "vllm-sr/mobius-1-flash-INT4", memoryGib: 12, revision: "ccc", platforms: { amd: "verified" }, testedOn: ["mi325x"] },
  ],
};

test("a format changes the model id, its memory, its state and every command", () => {
  const hw = { mi325x: { id: "mi325x", platform: "amd", brand: "AMD", displayName: "MI325X", perGpuGb: 256 } };
  const fp8 = withFormat(formatted, "fp8");
  assert.deepEqual([fp8.id, fp8.memoryGib, fp8.revision], ["vllm-sr/mobius-1-flash-FP8", 16, "bbb"]);
  assert.equal(serveCommand(fp8, "amd"), "vllm-sr serve vllm-sr/mobius-1-flash-FP8 -e --platform rocm --device-ids 0");
  assert.equal(
    serveCommand(fp8, "amd", { target: "kubernetes" }),
    "vllm-sr serve vllm-sr/mobius-1-flash-FP8 -e --platform rocm --target kubernetes --config config.yaml --namespace vllm-sr",
  );
  assert.match(kubernetesConfig(fp8), /- vllm-sr\/mobius-1-flash-FP8/);
  assert.match(requestExamples(fp8).curl, /"model": "vllm-sr\/mobius-1-flash-FP8"/);
  // No record of a run there lists FP8; the other formats have one.
  assert.equal(hardwareState(fp8, hw.mi325x, hw).state, "unverified");
  assert.equal(hardwareState(withFormat(formatted, "int4"), hw.mi325x, hw).state, "verified");
  assert.equal(withFormat(formatted, "nf4").id, "vllm-sr/mobius-1-flash");
});

test("a page's address names a format other than the model's own", () => {
  assert.equal(formatQuery(formatted, "fp8"), "format=fp8");
  assert.equal(formatQuery(formatted, "bf16"), "");
  assert.equal(formatQuery(formatted, undefined), "");
});

test("an address opens the format it names, and one of the time of judgment sets still opens the page", () => {
  const data = { dm: formatted, hardware: { mi325x: { id: "mi325x", platform: "amd", displayName: "MI325X", perGpuGb: 256 } } };
  assert.deepEqual(engineSelection(data, { format: "int4" }), { format: "int4", hw: "mi325x", target: "docker", replicas: 1, lang: "curl" });
  assert.equal(engineSelection(data, { judgment: "guardrails" }).format, "bf16");
});

test("a format opens on hardware it's verified on, not only the model", () => {
  const gpu = (id) => ({ id, platform: "amd", displayName: id, perGpuGb: 192 });
  const dm = { ...formatted, serving: { amd: { ...formatted.serving.amd, validatedOn: ["mi300x", "mi325x"] } } };
  dm.formats = formatted.formats.map((f) => (f.id === "bf16" ? { ...f, testedOn: ["mi300x", "mi325x"] } : f));
  const data = { dm, hardware: { mi300x: gpu("mi300x"), mi325x: gpu("mi325x") } };
  assert.deepEqual(["bf16", "fp8", "int4"].map((format) => engineSelection(data, { format }).hw), ["mi300x", "mi300x", "mi325x"]);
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

test("a harness's level is the one recipes/tools derives; anything else isn't listed", () => {
  assert.equal(supportOf(null, contract, "supported").level, "supported");
  assert.equal(supportOf(null, contract, "preview").level, "preview");
  assert.equal(supportOf(null, contract, null).level, null);
  assert.equal(supportOf(null, contract, "beta").level, null);
  assert.equal(supportOf(null, contract).level, null);
});

test("an undeclared or unknown status is open; not applicable leaves the count", () => {
  const s = supportOf({ checks: { connect: { status: "done", evidence: { test: "t.py::x" } }, identity: { status: "yes" }, subagents: { status: "not-applicable" } } }, contract, "preview");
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
  assert.deepEqual(routerSteps(listed, sel).docker.find((s) => s.id === "connect").support, { harness: "claude-code", title: "Claude Code", level: "preview", done: 8, applicable: 11 });
  const none = routerSteps({ ...data, harnesses: {} }, { ...sel, harness: undefined });
  assert.deepEqual(none.docker.map((s) => s.id), ["install", "serve", "dashboard", "ask"]);
  assert.deepEqual(none.kubernetes.map((s) => s.id), ["install", "export", "deploy", "ask"]);
});

test("the changelog and the model card summary come out of the Markdown", () => {
  const md = "# Changelog\n\n## 1.1.0 - 2026-12-21\n\n- B\n\n## [1.0.0] - 2026-12-20\n\n- A\n";
  assert.deepEqual(parseChangelog(md), [
    { version: "1.1.0", date: "2026-12-21", body: "- B" },
    { version: "1.0.0", date: "2026-12-20", body: "- A" },
  ]);
  assert.equal(summaryOf("# Title\n\nFirst line\nsecond line.\n\n## Next\n\nMore."), "First line second line.");
});

const HW = {
  cpu: { id: "cpu", platform: "cpu", displayName: "CPU", brand: "CPU" },
  mi300x: { id: "mi300x", platform: "amd", displayName: "MI300X", brand: "AMD", perGpuGb: 192 },
  mi325x: { id: "mi325x", platform: "amd", displayName: "MI325X", brand: "AMD", perGpuGb: 256 },
  mi355x: { id: "mi355x", platform: "amd", displayName: "MI355X", brand: "AMD", perGpuGb: 288 },
  h100: { id: "h100", platform: "nvidia", displayName: "H100", brand: "NVIDIA", perGpuGb: 80 },
  rtx_4090: { id: "rtx_4090", platform: "nvidia", displayName: "RTX 4090", brand: "NVIDIA", perGpuGb: 24 },
};
const flash = {
  title: "d3-flash", memoryGib: 32,
  platforms: { cpu: "verified", amd: "verified", nvidia: "unverified" },
  serving: { cpu: {}, amd: { validatedOn: ["mi300x", "mi325x"] }, nvidia: {} },
  // The hardware its records name.
  testedOn: ["cpu", "mi300x", "mi325x", "h200"],
};

test("hardware is verified, not yet verified, or not supported, each with its reason", () => {
  assert.deepEqual(hardwareState(flash, HW.cpu, HW), { state: "verified" });
  assert.deepEqual(hardwareState(flash, HW.mi300x, HW), { state: "verified" });
  assert.deepEqual(hardwareState(flash, HW.mi355x, HW), { state: "unverified", reason: "Verified on MI300X and MI325X" });
  assert.deepEqual(hardwareState(flash, HW.h100, HW), { state: "unverified" });
  assert.deepEqual(hardwareState(flash, HW.rtx_4090, HW), { state: "unsupported", kind: "memory", reason: "Needs 32 GiB per GPU; one RTX 4090 has 24 GB" });
  const noCuda = { ...flash, serving: { cpu: {}, amd: {} } };
  assert.deepEqual(hardwareState(noCuda, HW.h100, HW), { state: "unsupported", kind: "build", reason: "No d3-flash build for NVIDIA" });
  // 72 GiB is 77.3 GB: it fits an H100's 80 GB.
  const big = { ...flash, memoryGib: 72, platforms: { nvidia: "verified" }, testedOn: ["h100"] };
  assert.deepEqual(hardwareState(big, HW.h100, HW), { state: "verified" });
});

test("a claim no record names isn't shown as verified, and the state never carries a record", () => {
  const claimed = { ...flash, testedOn: ["h200"] };
  assert.deepEqual(hardwareState(claimed, HW.mi300x, HW), { state: "unverified" });
  assert.deepEqual(hardwareState(claimed, HW.cpu, HW), { state: "unverified" });
  for (const hw of Object.values(HW)) {
    assert.doesNotMatch(JSON.stringify(hardwareState(flash, hw, HW)), /record/i);
  }
});

test("hardware is offered by brand, each with its size and state, and what a model can't run on can be locked", () => {
  const big = { ...flash, title: "d3-turbo", memoryGib: 72, serving: { cpu: {}, nvidia: {} } };
  assert.deepEqual(byBrand(HW).map(([brand]) => brand), ["CPU", "AMD", "NVIDIA"]);
  assert.deepEqual(hardwareOption(big, HW.rtx_4090, HW, { lock: true }), { id: "rtx_4090", label: "RTX 4090 · 24 GB · not supported", disabled: true });
  assert.equal(hardwareOption(big, HW.rtx_4090, HW).disabled, false);
  assert.deepEqual([HW.cpu, HW.rtx_4090].map((h) => runsOn(big, h)), [true, false]);
});

test("an Engine link's hardware is kept only where the model runs", () => {
  const data = { dm: { ...flash, formats: [{ id: "bf16", modelId: "vllm-sr/d3-flash", ...flash }] }, hardware: HW };
  assert.equal(engineSelection(data, { hardware: "mi355x" }).hw, "mi355x");
  assert.equal(engineSelection(data, { hardware: "rtx_4090" }).hw, "cpu");
});

test("an Engine link and a hardware change never ask for more replicas than the node has GPUs", () => {
  const hardware = { cpu: { id: "cpu", platform: "cpu" }, one: { id: "one", platform: "nvidia", gpuCount: 1, perGpuGb: 80 }, eight: { id: "eight", platform: "amd", gpuCount: 8, perGpuGb: 256 } };
  const dm = { ...flash, formats: [{ id: "bf16", modelId: "vllm-sr/d3-flash", ...flash }] };
  const open = (hw) => engineSelection({ dm, hardware }, { hardware: hw, replicas: "8" });
  assert.equal(open("one").hw, "one");
  assert.equal(open("one").replicas, 1);
  assert.equal(open("one").loweredFrom, 8);
  assert.match(serveCommand(dm, "nvidia", { replicas: open("one").replicas }), /--device-ids 0$/);
  assert.equal(open("eight").replicas, 8);
  assert.equal(open("cpu").replicas, 8);
  assert.equal(open("eight").loweredFrom, undefined);
  assert.deepEqual(fitReplicas(8, hardware.one), { replicas: 1, loweredFrom: 8 });
  assert.deepEqual(fitReplicas(1, hardware.one), { replicas: 1 });
});

const signals = {
  agent: [{ name: "titles-agent", request_classes: ["auxiliary"] }],
  context: [{ name: "titles-context", max_tokens: "12K" }],
  turn_relation: [{ name: "relation-reask", labels: ["reask"] }],
  user_feedbacks: [{ name: "feedback-wrong-answer", labels: ["WRONG_ANSWER"] }],
};
const and = (...conditions) => ({ operator: "AND", conditions });

test("a decision's rule reads as words, and its group comes from the rule", () => {
  const planHard = { name: "plan-hard", rules: and({ type: "systemone", name: "role", label: "plan" }, { type: "systemone", name: "complexity", label: "hard" }) };
  assert.equal(ruleText(planHard.rules, signals), "Role is plan and complexity is hard");
  assert.equal(groupOf(planHard), "plan");
  const titles = { name: "titles", rules: and({ type: "agent", name: "titles-agent" }, { type: "context", name: "titles-context" }, { operator: "NOT", conditions: [{ type: "input_modality", name: "images" }] }) };
  assert.equal(ruleText(titles.rules, signals), "A harness's title call, under 12K tokens of context and without an image");
  assert.equal(groupOf(titles), "harness");
  assert.equal(groupOf({ name: "pictures", rules: and({ type: "input_modality", name: "images" }) }), "pictures");
  assert.equal(groupOf({ name: "escalate", move: "up", rules: and({ type: "user_feedback", name: "feedback-wrong-answer" }) }), "moves");
  assert.equal(ruleText(and({ type: "user_feedback", name: "feedback-wrong-answer" }, { type: "turn_relation", name: "relation-reask" }), signals), "Says the last answer was wrong and asks again");
  const fallback = { name: "implement", rules: { operator: "AND" } };
  assert.equal(ruleText(fallback.rules, signals), "anything no other decision takes");
  assert.equal(groupOf(fallback), "implement");
  assert.equal(groupOf({ name: "private", rules: and({ operator: "OR", conditions: [{ type: "systemone", name: "private" }, { type: "keyword", name: "private-cue" }] }) }), "private");
});

const diagramRecipe = {
  levels: ["free", "fast", "general", "strong", "max"],
  ladder: ["free", "fast", "general", "strong", "max"].map((model) => ({ model })),
  bindings: { plan: { start: "strong", effort: "high" }, implement: { start: "general" }, escalate: { ladder: true }, titles: { pool: "free-tier" } },
  signals,
  decisions: [
    { name: "titles", description: "Titles", rules: and({ type: "agent", name: "titles-agent" }), prompts: 1 },
    { name: "escalate", description: "Up", move: "up", rules: and({ type: "user_feedback", name: "feedback-wrong-answer" }), prompts: 2 },
    { name: "plan", description: "Plans", rules: and({ type: "systemone", name: "role", label: "plan" }), prompts: 3 },
    { name: "implement", description: "Work", rules: { operator: "AND" }, prompts: 1 },
  ],
};
const setup = {
  levels: { strong: ["anthropic/claude-opus-5.5"], general: ["anthropic/claude-sonnet-5.5"], max: ["anthropic/claude-fable-5.2"] },
  pools: { "free-tier": ["google/gemini-3.5-flash-lite"] },
  decisions: [
    { name: "titles", binding: { pool: "free-tier" }, steps: [{ pool: "free-tier", recommended: ["google/gemini-3.5-flash-lite"] }] },
    { name: "escalate", binding: { ladder: true }, steps: [] },
    { name: "plan", binding: { start: "strong", effort: "high" }, steps: [{ level: "strong", effort: "high", recommended: ["anthropic/claude-opus-5.5"] }] },
    { name: "implement", binding: { start: "general" }, steps: [{ level: "general", effort: "high", recommended: ["anthropic/claude-sonnet-5.5"] }] },
  ],
};
const levels = ["free", "fast", "general", "strong", "max"].map((id) => ({ id, title: id.charAt(0).toUpperCase() + id.slice(1) }));

test("the map leads every kind of new task to its level or pool, and sets the session's moves apart", () => {
  const model = mapModel(diagramRecipe, setup, levels);
  assert.deepEqual(model.groups.map((g) => [g.id, g.decisions.map((d) => d.target)]), [
    ["plan", ["level:strong"]], ["implement", ["level:general"]], ["harness", ["pool:free-tier"]],
  ]);
  // Only what a new task reaches; the free tier takes the color of a level.
  assert.deepEqual(model.targets.map((t) => [t.id, t.title, t.color]), [["level:strong", "Strong", "strong"], ["level:general", "General", "general"], ["pool:free-tier", "Free tier", "free"]]);
  assert.deepEqual(model.moves.map((m) => [m.id, m.decisions.map((d) => d.name)]), [["up", ["escalate"]]]);
  const plan = model.decisions.find((d) => d.name === "plan");
  assert.equal(stepText(plan, (id) => id.toUpperCase()), "STRONG, high effort");
  assert.equal(stepText(model.decisions.find((d) => d.name === "escalate")), "Moves to one step up the ladder, the effort first");
  assert.deepEqual(plan.models, ["anthropic/claude-opus-5.5"]);
});

test("every example has one strand, and strands to one model end side by side", () => {
  const two = { ...diagramRecipe, decisions: [...diagramRecipe.decisions, { name: "plan-hard", description: "Hard plans", rules: and({ type: "systemone", name: "role", label: "plan" }) }], bindings: { ...diagramRecipe.bindings, "plan-hard": { start: "strong" } } };
  const L = layoutMap(mapModel(two, setup, levels));
  assert.deepEqual(L.strands.map((s) => s.name), L.rows.map((r) => r.name));
  const strong = L.targets.find((t) => t.id === "level:strong");
  assert.equal(strong.h, 2 * GEOMETRY.strand);
  const ends = L.strands.filter((s) => s.target === "level:strong").map((s) => Number(s.line.split(",").at(-1)));
  assert.deepEqual(ends, [strong.y - GEOMETRY.strand / 2, strong.y + GEOMETRY.strand / 2]);
  assert.ok(L.rows.at(-1).y < L.height);
  assert.deepEqual(L.rows.map((r) => r.groupTitle), ["Plan", null, "Implement", "Harness calls"]);
});

const pack = { id: "closed-models", levels: { free: ["google/gemini-3.5-flash-lite"], fast: ["anthropic/claude-haiku-5.5"], general: ["anthropic/claude-sonnet-5.5"], strong: ["anthropic/claude-opus-5.5"], max: ["anthropic/claude-fable-5.2"] }, models: {} };
const sessionRecipe = {
  ...diagramRecipe,
  ladder: [{ model: "free" }, { model: "fast" }, { model: "general", effort: "high" }, { model: "strong", effort: "high" }, { model: "max", effort: "high" }, { model: "max.1", effort: "high" }],
  decisions: [{ name: "plan" }, { name: "deeper", move: "up" }, { name: "implement" }, { name: "keep-satisfied", move: "keep" }, { name: "quick-free" }],
  turns: { plan: "Plan the cache: the keys, the eviction and the tests, and how we roll it out to the whole fleet", deeper: "Think harder.", implement: "Write it.", "keep-satisfied": "Go on.", "quick-free": "Which flag?" },
};
const sessionSetup = { ...setup, decisions: [...setup.decisions, { name: "quick-free", steps: [{ pool: "free-tier", recommended: ["google/gemini-3.5-flash-lite"] }] }] };

test("a session climbs a step when it's asked to, stays when it's told to go on, and leaves small questions to a small model", () => {
  const { lanes, turns } = sessionOf(sessionRecipe, sessionSetup, pack, levels);
  assert.deepEqual(lanes.map((l) => l.id), ["max", "strong", "general", "fast", "free"]);
  assert.deepEqual(turns.map((t) => [t.name, lanes[t.lane].id]), [["plan", "strong"], ["deeper", "max"], ["implement", "general"], ["keep-satisfied", "general"], ["quick-free", "free"]]);
  assert.equal(lanes[0].model.title, "Claude Fable 5.2");
  const ends = endsOf({ ...sessionRecipe, turns: { ...sessionRecipe.turns, "plan-hard": "Design it." } }, { ...sessionSetup, decisions: [...sessionSetup.decisions, { name: "plan-hard", steps: [{ level: "strong", effort: "high" }] }] }, pack, levels);
  assert.deepEqual([ends.hard.level, ends.small.level], ["strong", "free"]);
});

test("a long prompt is cut at its first clause", () => {
  assert.equal(firstClause("Plan the agenda for tomorrow's call."), "Plan the agenda for tomorrow's call.");
  assert.equal(firstClause("Plan how to add a timeout to our job runner: the API, the error path and all of its tests."), "Plan how to add a timeout to our job runner…");
  assert.equal(firstClause("Confidential: summarize this complaint from one of our customers, who writes about a late refund."), "Confidential: summarize this complaint from one of our customers…");
  assert.equal(firstClause("Which flag prints the version? Here is the README of the command-line tool that we have used for years: usage"), "Which flag prints the version?");
  assert.equal(firstClause("Design the power network for a 1,000 A package with every rail, sequenced and checked", 60), "Design the power network for a 1,000 A package with every…");
  assert.equal(firstClause("Just the answer, quickly: which file do I change? One line."), "Just the answer, quickly: which file do I change?");
  assert.equal(firstClause("Confidential: here are our unreleased results by region. Build a forecast for the next year with three scenarios.", 60), "Confidential: here are our unreleased results by region…");
});

test("the band holds each turn's lane and glides to the next one's", () => {
  const g = { axis: "x", first: 10, pitch: 50, origin: 0, column: 100, start: 0, end: 300, thick: 20, glide: 40, glideMore: 0 };
  const pts = bandCenter([1, 0, 0], g);
  assert.deepEqual(pts.map((p) => [p.at, p.to]), [[0, 60], [80, 60], [120, 10], [300, 10]]);
  assert.equal(bandLine(pts, g), "M0,60L80,60C100,60 100,10 120,10L300,10");
  assert.match(bandBody(pts, g), /^M0,50L80,50C100,50 100,0 120,0L300,0L300,20L120,20C100,20 100,70 80,70L0,70Z$/);
  assert.deepEqual(bandStops([1, 0, 0], g).map((s) => s.lane), [1, 1, null, 0, 0]);
});

test("search ranks title matches first, then recipes before models and harnesses", () => {
  const index = [
    { type: "model", title: "vllm-sr/d3-flash", detail: "Decision model", terms: "decision-3" },
    { type: "recipe", title: "Private Assistant", detail: "Routing recipe", terms: "hybrid-ai privacy local" },
    { type: "harness", title: "Claude Code", detail: "Harness", terms: "messages" },
    { type: "recipe", title: "Software Engineering", detail: "Routing recipe", terms: "code" },
  ];
  assert.deepEqual(search(index, "hybrid").map((e) => e.title), ["Private Assistant"]);
  assert.deepEqual(search(index, "d3").map((e) => e.title), ["vllm-sr/d3-flash"]);
  assert.deepEqual(search(index, "routing").map((e) => e.title), ["Private Assistant", "Software Engineering"]);
  assert.deepEqual(search(index, "claude code").map((e) => e.title), ["Claude Code"]);
  assert.deepEqual(search(index, "   "), []);
});

test("a model is one result: naming a format opens it there, and new models come before the others", () => {
  const model = (slug, extra = {}) => ({
    type: "model", title: `vllm-sr/${slug}`, detail: "Decision model", terms: "bf16", href: `/e/${slug}/`,
    formats: [{ id: "bf16", modelId: `vllm-sr/${slug}` }], ...extra,
  });
  const index = [model("d3-flash"), model("vela3-flash"), model("mobius-1-flash", {
    isNew: true, terms: "bf16 fp8 int4", formats: formatted.formats.map((f) => ({ id: f.id, modelId: f.modelId })),
  }), model("mobius-1", { isNew: true })];
  const hrefs = (q) => search(index, q).map((e) => e.href);
  assert.deepEqual(hrefs("fp8"), ["/e/mobius-1-flash/?format=fp8"]);
  assert.deepEqual(hrefs("int4"), ["/e/mobius-1-flash/?format=int4"]);
  assert.deepEqual(hrefs("mobius-1-flash-FP8"), ["/e/mobius-1-flash/?format=fp8"]);
  assert.equal(search(index, "vllm-sr/mobius-1-flash-INT4")[0].title, "vllm-sr/mobius-1-flash-INT4");
  assert.deepEqual(hrefs("mobius"), ["/e/mobius-1-flash/", "/e/mobius-1/"], "the new ones in their own order");
  assert.deepEqual(hrefs("mobius-1"), ["/e/mobius-1/", "/e/mobius-1-flash/"], "the one it names first");
  assert.deepEqual(hrefs("new"), ["/e/mobius-1-flash/", "/e/mobius-1/"]);
  assert.deepEqual(hrefs("flash"), ["/e/mobius-1-flash/", "/e/d3-flash/", "/e/vela3-flash/"]);
  assert.equal(namedFormat(formatted.formats, ["flash"]), null);
});

test("models read as names with their family's mark", () => {
  assert.equal(modelTitle("anthropic/claude-sonnet-5.5"), "Claude Sonnet 5.5");
  assert.equal(modelTitle("openai/gpt-6.2-astra"), "GPT-6.2 Astra");
  assert.equal(modelTitle("qwen/qwen3.6-35b-a3b", "Qwen/Qwen3.6-35B-A3B"), "Qwen3.6-35B-A3B");
  assert.equal(modelLogo("anthropic/claude-opus-5.5"), "claude");
  assert.equal(modelLogo("google/gemma-4-e4b-it"), "gemma");
  assert.equal(modelLogo("zai/glm-5.3-flash"), "zai");
  assert.equal(modelLogo("moonshot/kimi-k3"), "kimi");
  assert.equal(modelLogo("openai/gpt-6.2-sol"), "openai");
});

test("a link with a style's old id opens the style it became, and says so", () => {
  const renamed = {
    ...data,
    recipe: { ...data.recipe, packs: ["open-weights", "closed-models"], defaultPack: "open-weights" },
    packs: {
      "open-weights": { id: "open-weights", title: "Open Weights", levels: {}, models: {} },
      "closed-models": { id: "closed-models", title: "Closed Models", aliases: ["frontier-api"], levels: {}, models: {} },
    },
  };
  const sel = routerSelection(renamed, { style: "frontier-api" });
  assert.equal(sel.pack, "closed-models");
  assert.equal(sel.styleRenamedFrom, "frontier-api");
  assert.equal(routerSelection(renamed, {}).pack, "open-weights");
  assert.equal(routerSelection(renamed, {}).styleRenamedFrom, undefined);
});

test("a page opens on the CPU default, and GPU hardware takes the GPU default", () => {
  const defaults = {
    ...data,
    recipe: { ...data.recipe, defaultDecisionModel: "vllm-sr/vela3.1-fast", decisionModelDefaults: { cpu: "vllm-sr/vela3.1-fast", gpu: "vllm-sr/d3-flash" } },
    decisionModels: {
      "vllm-sr/vela3.1-fast": { id: "vllm-sr/vela3.1-fast", slug: "vela3.1-fast", memoryGib: 15, platforms: { cpu: "verified", amd: "verified" }, serving: { cpu: {}, amd: {} } },
      "vllm-sr/d3-flash": { id: "vllm-sr/d3-flash", slug: "d3-flash", memoryGib: 32, platforms: { cpu: "verified", amd: "verified" }, serving: { amd: { validatedOn: ["mi300x"] } } },
    },
  };
  assert.deepEqual([routerSelection(defaults, {}).hw, routerSelection(defaults, {}).dm], ["cpu", "vllm-sr/vela3.1-fast"]);
  assert.equal(decisionModelFor(defaults, "mi300x"), "vllm-sr/d3-flash");
  assert.equal(decisionModelFor(defaults, "cpu"), "vllm-sr/vela3.1-fast");
});

// `next build` renders each page's first state only, so a component a choice brings up later would
// fail in the reader's browser.
test("every component a file uses is imported or defined there", () => {
  const src = new URL("../../src/", import.meta.url);
  const files = fs.readdirSync(src, { recursive: true }).filter((f) => /\.jsx?$/.test(f));
  assert.ok(files.length > 20);
  for (const file of files) {
    const text = fs.readFileSync(new URL(file, src), "utf8");
    const used = new Set([...text.matchAll(/<([A-Z]\w*)[\s/>]/g)].map((m) => m[1]));
    for (const name of used) {
      assert.ok(new RegExp(`(?:import[^;]*|function |const |[{,]\\s*(?:\\w+: )?)\\b${name}\\b`).test(text), `${file}: ${name}`);
    }
  }
});
