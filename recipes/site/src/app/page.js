import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { byId, loadContent } from "@/lib/content";
import { homeRecipes, styleChoices } from "@/lib/catalog";
import { SessionStage } from "@/components/SessionStage";
import { RecipeIndex } from "@/components/HomeSections";
import { StartBlock } from "@/components/StartBlock";
import { TITLE } from "@/components/ui";

export const metadata = {
  title: { absolute: "vLLM-SR Recipes: agent-native routing for any model, on any hardware" },
};

export default function HomePage() {
  const content = loadContent();
  const recipes = homeRecipes(content);
  const harnesses = content.harnesses.filter((h) => h.connect).map((h) => ({ id: h.id, title: h.title, command: h.connect.command }));
  return (
    <main>
      <section className="overflow-x-clip pb-20 pt-14 sm:pt-20 lg:pb-28">
        <div className="wrap">
          <div className="grid items-end gap-x-16 gap-y-8 xl:grid-cols-[minmax(0,1fr)_25rem]">
            <h1 className="text-[2.375rem] font-semibold leading-[1.04] tracking-[-0.042em] sm:text-display">
              Every agent turn,<br />on the right model.
            </h1>
            <div className="xl:pb-1.5">
              <p className="text-balance text-lead text-muted-foreground">Routing recipes for any model, on any hardware.</p>
              <div className="mt-7 flex flex-wrap gap-3">
                <a href="#recipes" className="btn btn-solid flex-1 px-4 sm:flex-none sm:px-6">Choose a recipe</a>
                <Link prefetch={false} href="/engine/" className="btn btn-line flex-1 px-4 sm:flex-none sm:px-6">Serve one model</Link>
              </div>
            </div>
          </div>
          <div className="mt-14 lg:mt-20">
            <SessionStage recipes={recipes} styles={styleChoices(content)} />
          </div>
        </div>
      </section>

      <section id="recipes" aria-labelledby="recipes-title" className="scroll-mt-16 pb-24 lg:pb-32">
        <div className="wrap">
          <h2 id="recipes-title" className={TITLE}>A recipe for each kind of work.</h2>
          <div className="mt-10 lg:mt-14"><RecipeIndex recipes={recipes} /></div>
        </div>
      </section>

      <section aria-labelledby="start" className="dark bg-background py-20 text-foreground lg:py-28">
        <div className="wrap"><StartBlock recipe={byId(content.recipes, "software-engineering") || content.recipes[0]} harnesses={harnesses} /></div>
      </section>
    </main>
  );
}
