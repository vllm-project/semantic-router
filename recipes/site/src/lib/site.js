export const SITE = {
  name: "vLLM-SR Recipes",
  url: process.env.RECIPES_SITE_URL || "https://recipes.vllm-sr.ai",
  description: "Agent-native routing recipes for vLLM Semantic Router: pick a recipe, your models and hardware, and copy the commands that run it.",
  repo: "https://github.com/vllm-project/semantic-router",
  recipesTree: "https://github.com/vllm-project/semantic-router/tree/main/recipes",
  docs: "https://vllm-sr.ai/docs/intro",
  harnessSupportDocs: "https://vllm-sr.ai/docs/installation/agent-harness-support",
  home: "https://vllm-sr.ai",
  vllmRecipes: "https://recipes.vllm.ai",
};

export const OG_IMAGE = { url: "/brand/vllm-sr-logo.social.png", width: 2802, height: 1320, alt: "vLLM Semantic Router" };

// decision-3 -> Decision 3, vela-3 -> Vela 3.
export function familyTitle(id) {
  return String(id || "").split("-").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
}

export const THEME_KEY = "vsr-recipes-theme";
// The system's theme unless the reader chose one, applied before the first paint.
export const THEME_SCRIPT = `try{var t=localStorage.getItem("${THEME_KEY}");if(t==="dark"||(t!=="light"&&matchMedia("(prefers-color-scheme: dark)").matches))document.documentElement.classList.add("dark")}catch(e){}`;
