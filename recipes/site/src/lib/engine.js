// Engine mode: `vllm-sr serve <model> -e` for one decision model, its readiness check, and a request
// that shows what it answers, in curl, Python and TypeScript.

export const ENGINE_PORT = 8899;
export const ENGINE_URL = `http://localhost:${ENGINE_PORT}`;
export const K8S_NAMESPACE = "vllm-sr";
export const K8S_CONFIG_FILE = "config.yaml";
export const K8S_SERVICE = "semantic-router";

export function kubernetesConfig(dm, file = K8S_CONFIG_FILE) {
  return [
    `cat <<'EOF' > ${file}`,
    "version: v0.5",
    "listeners:",
    `  - name: http-${ENGINE_PORT}`,
    "    address: 0.0.0.0",
    `    port: ${ENGINE_PORT}`,
    "    timeout: 300s",
    "    apis:",
    "      systemone:",
    "        models:",
    `          - ${dm.id}`,
    "global:",
    "  router:",
    "    enabled: false",
    "EOF",
  ].join("\n");
}

export function portForwardCommand({ namespace = K8S_NAMESPACE, service = K8S_SERVICE, port = ENGINE_PORT } = {}) {
  return `kubectl port-forward -n ${namespace} svc/${service} ${port}:${port}`;
}

export function serveCommand(dm, platform, { target = "docker", replicas = 1, config = K8S_CONFIG_FILE } = {}) {
  const serving = dm.serving?.[platform] || {};
  const args = serving.args?.length ? serving.args : ["--platform", platform === "amd" ? "rocm" : platform === "nvidia" ? "cuda" : "cpu"];
  const parts = [`vllm-sr serve ${dm.id} -e`, args.join(" ")];
  if (target === "kubernetes") {
    parts.push(`--target kubernetes --config ${config} --namespace ${K8S_NAMESPACE}`);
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

export function engineSteps(dm, platform, { target = "docker", replicas = 1 } = {}) {
  const serve = {
    id: "serve",
    title: `Serve ${dm.title}`,
    code: serveCommand(dm, platform, { target, replicas }),
  };
  const ready = {
    id: "ready",
    title: "Check it's ready",
    summary: "The Engine lists the models it serves once they're loaded.",
    code: readiness(),
  };
  if (target === "kubernetes") {
    return [
      {
        id: "config",
        title: "Write the Engine config",
        summary: "Kubernetes requires an existing complete config (no setup mode) that publishes this model on the System One listener.",
        code: kubernetesConfig(dm),
      },
      {
        ...serve,
        summary: `It deploys the Engine with Helm in the ${K8S_NAMESPACE} namespace using ${K8S_CONFIG_FILE}; open weights at a pinned revision, no credentials.`,
      },
      {
        id: "access",
        title: "Forward the Service locally",
        summary: `Run this in another terminal (or use the port-forward command printed by the CLI) so localhost:${ENGINE_PORT} reaches the cluster Service.`,
        code: portForwardCommand(),
      },
      ready,
    ];
  }
  return [serve, ready];
}

export function readiness(base = ENGINE_URL) {
  return `curl -s ${base}/v1/systemone/models`;
}

// One short text, and a question of each kind the model answers about it.
const STATE = "Order A-58213 arrived with a cracked screen. Please send a new one before Friday.";
const SIGNED = `${STATE} Jane Doe, jane.doe@example.com`;
const QUESTIONS = [
  ["choice", "team", {
    instructions: "Which team should answer this message?",
    criteria: { support: "Repairs and replacements", billing: "Payments and refunds", sales: "Prices and new orders" },
  }],
  ["noul", "deadline", { instructions: "Does the customer set a deadline?" }],
  ["score", "mood", { instructions: "How upset is the customer?", criteria: ["Calm", "Annoyed", "Angry"] }],
  ["span", "contact", { instructions: "Mark the customer's name and mail address.", criteria: ["person", "email"] }],
];
const EXTRACT = ["extract", "order", { instructions: "The order number" }];

export function exampleRequest(dm) {
  const asked = [
    ...QUESTIONS.filter(([type]) => dm.questionTypes.includes(type)),
    ...((dm.apiQuestionTypes || []).includes("extract") ? [EXTRACT] : []),
  ];
  return { state: dm.questionTypes.includes("span") ? SIGNED : STATE, questions: Object.fromEntries(asked.map(([type, name, q]) => [name, { type, ...q }])) };
}

export function requestExamples(dm, base = ENGINE_URL) {
  const body = { model: dm.id, ...exampleRequest(dm) };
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
