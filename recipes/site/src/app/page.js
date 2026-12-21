import { loadContent } from "@/lib/content";
import { categoryGroups, featuredRecipes, modeAnimation, worksWith } from "@/lib/catalog";
import { ModeSwitch } from "@/components/ModeSwitch";
import { ModeAnimation } from "@/components/ModeAnimation";
import { CategoryGrid, FeaturedRecipes, WorksWith } from "@/components/HomeSections";

export const metadata = {
  title: { absolute: "vLLM-SR Recipes: agent-native routing for any model, on any hardware" },
};

export default function HomePage() {
  const content = loadContent();
  const animation = modeAnimation(content);
  return (
    <main>
      <section className="relative overflow-hidden border-b border-border">
        <div className="hero-glow absolute inset-0 pointer-events-none" aria-hidden />
        <div className="relative max-w-[1480px] mx-auto px-4 sm:px-6 py-10 sm:py-14 grid gap-8 lg:grid-cols-[minmax(0,1fr)_minmax(0,640px)] lg:items-center">
          <div className="space-y-5">
            <p className="text-[12px] font-semibold uppercase tracking-widest text-accent-text">vLLM-SR Recipes</p>
            <h1 className="text-[34px] sm:text-5xl font-semibold tracking-tight leading-[1.05]">
              Every agent turn,<br />on the right model.
            </h1>
            <p className="text-base sm:text-lg text-muted-foreground">Agent-native routing for any model, on any hardware. One command to start.</p>
            <ModeSwitch current="router" />
          </div>
          {animation && <ModeAnimation mode="router" {...animation} />}
        </div>
      </section>
      <div className="max-w-[1480px] mx-auto px-4 sm:px-6 py-10 space-y-12">
        <FeaturedRecipes recipes={featuredRecipes(content)} />
        <CategoryGrid categories={categoryGroups(content)} />
        <WorksWith harnesses={worksWith(content)} />
      </div>
    </main>
  );
}
