// The marks the site shows, served from public/logos/ (sources and licenses in
// public/logos/SOURCES.json). `mono` marks are single-color glyphs drawn in the text color, so
// they follow the theme; `dark` names a variant for dark backgrounds.

export const LOGOS = {
  // Harnesses.
  "claude-code": { file: "claudecode-color.svg", title: "Claude Code" },
  codex: { file: "codex-color.svg", title: "Codex" },
  opencode: { file: "opencode.svg", title: "OpenCode", mono: true },
  openclaw: { file: "openclaw-color.svg", title: "OpenClaw" },
  antigravity: { file: "antigravity-color.svg", title: "Antigravity" },
  "deepseek-harness": { file: "deepseek-color.svg", title: "DeepSeek Harness" },
  pi: { file: "pi-logo.svg", title: "Pi" },
  "copilot-cli": { file: "githubcopilot.svg", title: "Copilot CLI", mono: true },
  // Model vendors and families.
  anthropic: { file: "anthropic.svg", title: "Anthropic", mono: true },
  claude: { file: "claude-color.svg", title: "Claude" },
  openai: { file: "openai.svg", title: "OpenAI", mono: true },
  google: { file: "google-color.svg", title: "Google" },
  gemini: { file: "gemini-color.svg", title: "Gemini" },
  gemma: { file: "gemma-color.svg", title: "Gemma" },
  qwen: { file: "qwen-color.svg", title: "Qwen" },
  deepseek: { file: "deepseek-color.svg", title: "DeepSeek" },
  moonshot: { file: "moonshot.svg", title: "Moonshot AI", mono: true },
  kimi: { file: "kimi-color.svg", dark: "kimi-color.dark.svg", title: "Kimi" },
  zai: { file: "zai.svg", title: "Z.ai", mono: true },
  vllm: { file: "vllm-color.svg", title: "vLLM" },
  huggingface: { file: "huggingface-color.svg", title: "Hugging Face" },
  // Hardware vendors. AMD's logo is a wordmark, wider than tall.
  amd: { file: "amd-logo.svg", title: "AMD", mono: true, aspect: 800 / 190.8 },
  nvidia: { file: "nvidia-color.svg", title: "NVIDIA" },
  // The project's own mark, copied from website/static/img/ at build time.
  "vllm-sr": { src: "/brand/vllm-sr-mark.svg", title: "vLLM Semantic Router" },
};

export function logoSrc(id, dark = false) {
  const logo = LOGOS[id];
  if (!logo) return null;
  if (logo.src) return logo.src;
  return `/logos/${dark && logo.dark ? logo.dark : logo.file}`;
}

// A model's mark: its family where the id names one, else its publisher's.
const FAMILIES = [
  [/claude/, "claude"], [/gemini/, "gemini"], [/gemma/, "gemma"], [/kimi/, "kimi"], [/glm/, "zai"],
  [/qwen/, "qwen"], [/deepseek/, "deepseek"], [/\bgpt|\/o\d/, "openai"],
];
const PUBLISHERS = { anthropic: "anthropic", openai: "openai", google: "google", gemini: "google", qwen: "qwen", deepseek: "deepseek", moonshot: "moonshot", zai: "zai", vllm: "vllm" };

export function modelLogo(id) {
  const s = String(id || "").toLowerCase();
  for (const [re, logo] of FAMILIES) if (re.test(s)) return logo;
  return PUBLISHERS[s.split("/")[0]] || null;
}

// The service a model is reached through, as a pack names it.
export function providerLogo(provider) {
  return PUBLISHERS[provider] || null;
}

export function brandLogo(brand) {
  return { AMD: "amd", NVIDIA: "nvidia" }[brand] || null;
}

// A readable model name: a self-hosted model's Hugging Face name, else the public id's name with
// its words capitalized (anthropic/claude-sonnet-5.5 -> Claude Sonnet 5.5, openai/gpt-6.2-astra -> GPT-6.2 Astra).
export function modelTitle(id, hfId) {
  if (hfId) return hfId.split("/").pop();
  const name = String(id || "").split("/").pop();
  return name.split("-").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ").replace(/^Gpt (\S+)/, "GPT-$1");
}
