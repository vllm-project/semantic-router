import { ArrowRight } from "lucide-react";
import { routerData } from "@/lib/builder-data";
import { homeRecipes } from "@/lib/catalog";
import { routerSelection } from "@/lib/selection";
import { OG_IMAGE, SITE } from "@/lib/site";
import { Disclosure, PageNav } from "@/components/ui";
import { Markdown } from "@/components/Markdown";
import { RouterBuilder } from "@/components/RouterBuilder";

export function RecipeView({ content, recipe }) {
  const data = routerData(content, recipe);
  const source = `${SITE.repo}/tree/main/recipes/${recipe.source}`;
  return (
    <main>
      <PageNav label="Routing recipes" items={homeRecipes(content).map((r) => ({ href: `/r/${r.id}/`, title: r.title, current: r.id === recipe.id }))} />
      <header className="wrap grid items-end gap-x-16 gap-y-7 pb-12 pt-14 sm:pt-20 lg:grid-cols-[minmax(0,1fr)_28rem] lg:pb-14">
        <h1 className="text-[2.375rem] font-semibold leading-[1.04] tracking-[-0.042em] sm:text-[4rem]">{recipe.title}</h1>
        <p className="text-pretty text-lead text-muted-foreground lg:pb-1">{recipe.summary}</p>
      </header>

      <RouterBuilder data={data} initial={routerSelection(data)}>
        <Disclosure id="model-card" title="Model card"><div className="max-w-[46rem]"><Markdown>{recipe.readme}</Markdown></div></Disclosure>
        {recipe.changelog.length > 0 && (
          <Disclosure id="changelog" title="Changelog">
            <ol className="space-y-8">
              {recipe.changelog.map((e) => (
                <li key={`${e.version}-${e.date}`} className="grid gap-x-12 gap-y-2 lg:grid-cols-[minmax(0,4fr)_minmax(0,9fr)]">
                  <p><span className="font-mono text-[15px]">{e.version}</span> <span className="ml-2 text-[15px] text-muted-foreground">{e.date}</span></p>
                  <Markdown className="md">{e.body}</Markdown>
                </li>
              ))}
            </ol>
          </Disclosure>
        )}
        <p className="mt-10 flex flex-wrap items-center gap-x-7 gap-y-3 text-[15px] text-muted-foreground">
          <span>Version {recipe.version}{recipe.dateUpdated ? `, ${recipe.dateUpdated}` : ""}</span>
          {recipe.files.map((f) => (
            <a key={f} href={`${SITE.repo}/blob/main/recipes/${recipe.source}/${f}`} className="font-mono text-[14px] transition-colors hover:text-foreground">{f}</a>
          ))}
          <a href={source} className="go lg:ml-auto">On GitHub <ArrowRight size={16} aria-hidden /></a>
          <a href={`${SITE.repo}/edit/main/recipes/${recipe.source}/recipe.yaml`} className="go">Edit it <ArrowRight size={16} aria-hidden /></a>
        </p>
      </RouterBuilder>
    </main>
  );
}

export function recipeMetadata(recipe, path) {
  return {
    title: `${recipe.title} routing recipe`,
    description: recipe.summary || recipe.description,
    alternates: { canonical: path },
    openGraph: { title: `${recipe.title} · vLLM-SR routing recipe`, description: recipe.summary || recipe.description, url: path, images: [OG_IMAGE] },
  };
}
