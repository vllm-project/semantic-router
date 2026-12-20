export const SITE = {
  name: "vLLM-SR Recipes",
  url: process.env.RECIPES_SITE_URL || "https://recipes.vllm-sr.ai",
  description: "Agent-native routing recipes for vLLM Semantic Router: pick a recipe, your models and hardware, and copy the commands that run it.",
  repo: "https://github.com/vllm-project/semantic-router",
  recipesTree: "https://github.com/vllm-project/semantic-router/tree/main/recipes",
  docs: "https://vllm-sr.ai/docs/intro",
  home: "https://vllm-sr.ai",
  vllmRecipes: "https://recipes.vllm.ai",
};

// decision-3 -> Decision 3, vela-3 -> Vela 3.
export function familyTitle(id) {
  return String(id || "").split("-").map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
}

export const THEME_KEY = "vsr-recipes-theme";
// Light by default; a stored choice of dark applies before the first paint.
export const THEME_SCRIPT = `try{if(localStorage.getItem("${THEME_KEY}")==="dark")document.documentElement.classList.add("dark")}catch(e){}`;
