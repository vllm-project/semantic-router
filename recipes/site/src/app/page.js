import { loadContent } from "@/lib/content";
import { recipeCards, recipeGroups, worksWith } from "@/lib/catalog";
import { RecipeCatalog } from "@/components/RecipeCatalog";
import { ModeSwitch } from "@/components/ModeSwitch";

export const metadata = {
  title: { absolute: "vLLM-SR Recipes: agent-native routing for any model, on any hardware" },
};

export default function HomePage() {
  const content = loadContent();
  return (
    <main className="max-w-[1480px] mx-auto px-4 sm:px-6 py-8">
      <header className="mb-6 space-y-3">
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight">vLLM-SR Recipes</h1>
        <p className="text-sm text-muted-foreground max-w-3xl">
          Agent-native routing recipes for <a href="https://vllm-sr.ai" className="text-vsr-blue-strong dark:text-vsr-blue underline underline-offset-2">vLLM Semantic Router</a>.
          Pick a recipe, a style of recommended models and the hardware for its decision model, then start it with one
          command: <code className="font-mono text-[12px] bg-muted px-1 py-0.5 rounded">vllm-sr serve --recipe</code>. You
          choose the models in the Dashboard, from any provider or your own servers, and connect your agent.
        </p>
        <ModeSwitch current="router" />
      </header>
      <RecipeCatalog recipes={recipeCards(content)} groups={recipeGroups(content)} worksWith={worksWith(content)} />
    </main>
  );
}
