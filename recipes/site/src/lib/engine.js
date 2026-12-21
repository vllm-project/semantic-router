// Engine mode: `vllm-sr serve <model> -e` for one decision model, its readiness check, and a
// judgment set's request in curl, Python and TypeScript.

export const ENGINE_PORT = 8899;
export const ENGINE_URL = `http://localhost:${ENGINE_PORT}`;

export function serveCommand(dm, platform, { target = "docker", replicas = 1 } = {}) {
  const serving = dm.serving?.[platform] || {};
  const args = serving.args?.length ? serving.args : ["--platform", platform === "amd" ? "rocm" : platform === "nvidia" ? "cuda" : "cpu"];
  const parts = [`vllm-sr serve ${dm.id} -e`, args.join(" ")];
  if (target === "kubernetes") {
    parts.push("--target kubernetes --namespace vllm-sr");
    if (replicas > 1) parts.push(`${serving.replicasFlag || "-dp"} ${replicas}`);
  } else if (platform !== "cpu") {
    parts.push(replicas > 1
      ? `${serving.replicasFlag || "-dp"} ${replicas} --device-ids ${Array.from({ length: replicas }, (_, i) => i).join(",")}`
      : "--device-ids 0");
  } else if (replicas > 1) {
    parts.push(`${serving.replicasFlag || "-dp"} ${replicas}`);
  }
  return parts.join(" ");
}

export function readiness(base = ENGINE_URL) {
  return `curl -s ${base}/v1/systemone/models`;
}

function requestBody(dm, judgmentSet) {
  return { model: dm.id, ...(judgmentSet?.request || {}) };
}

export function requestExamples(dm, judgmentSet, base = ENGINE_URL) {
  const body = requestBody(dm, judgmentSet);
  const json = JSON.stringify(body, null, 2);
  const indented = (s, pad) => s.split("\n").map((l, i) => (i ? pad + l : l)).join("\n");
  const pyLiteral = toPython(body, 1);
  return {
    curl: `curl -s ${base}/v1/systemone \\\n  -H 'content-type: application/json' \\\n  -d '${json.replace(/'/g, "'\\''")}'`,
    python: [
      "import requests",
      "",
      "response = requests.post(",
      `    "${base}/v1/systemone",`,
      `    json=${indented(pyLiteral, "    ")},`,
      "    timeout=60,",
      ")",
      "response.raise_for_status()",
      "for name, answer in response.json()[\"answers\"].items():",
      "    print(name, answer)",
    ].join("\n"),
    typescript: [
      `const response = await fetch("${base}/v1/systemone", {`,
      "  method: \"POST\",",
      "  headers: { \"content-type\": \"application/json\" },",
      `  body: JSON.stringify(${indented(json, "  ")}),`,
      "});",
      "if (!response.ok) throw new Error(`System One answered ${response.status}`);",
      "const { answers } = await response.json();",
      "console.log(answers);",
    ].join("\n"),
  };
}

// A JSON value as a Python literal, indented like json.dumps(indent=4).
function toPython(value, depth = 0) {
  const pad = "    ".repeat(depth);
  const inner = "    ".repeat(depth + 1);
  if (value === null) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "number") return String(value);
  if (Array.isArray(value)) {
    if (!value.length) return "[]";
    return `[\n${value.map((v) => inner + toPython(v, depth + 1)).join(",\n")},\n${pad}]`;
  }
  const entries = Object.entries(value);
  if (!entries.length) return "{}";
  return `{\n${entries.map(([k, v]) => `${inner}${JSON.stringify(k)}: ${toPython(v, depth + 1)}`).join(",\n")},\n${pad}}`;
}

export function memoryNote(dm, hw) {
  if (!dm?.memoryGib || !hw) return null;
  if (hw.platform === "cpu") return `Needs ${dm.memoryGib} GiB of memory or more.`;
  return hw.perGpuGb >= dm.memoryGib
    ? `Needs ${dm.memoryGib} GiB; fits on one ${hw.displayName} GPU (${hw.perGpuGb} GB).`
    : `Needs ${dm.memoryGib} GiB, more than one ${hw.displayName} GPU has (${hw.perGpuGb} GB).`;
}
