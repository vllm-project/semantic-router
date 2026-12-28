import { ExternalLink, FileText, Pencil } from "lucide-react";
import { routerData } from "@/lib/builder-data";
import { categoryGroups } from "@/lib/catalog";
import { routerSelection } from "@/lib/selection";
import { OG_IMAGE, SITE } from "@/lib/site";
import { Badge } from "@/components/ui";
import { Markdown } from "@/components/Markdown";
import { RouterBuilder } from "@/components/RouterBuilder";
import { CategorySidebar } from "@/components/CategorySidebar";
import { recipeIcon } from "@/components/icons";

export function RecipeView({ content, recipe }) {
  const data = routerData(content, recipe);
  const initial = routerSelection(data);
  const Icon = recipeIcon(recipe.id);
  const category = content.taxonomy.categories.find((c) => c.id === recipe.category);
  const source = `${SITE.repo}/tree/main/recipes/${recipe.source}`;

  return (
    <div className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:grid lg:grid-cols-[230px_minmax(0,1fr)] lg:gap-8">
      <CategorySidebar categories={categoryGroups(content)} current={recipe.id} />
      <main className="py-6 min-w-0">
        <header className="mb-6">
          <div className="flex items-start gap-4">
            <span className="w-12 h-12 rounded-2xl bg-vsr-blue/10 text-accent-text flex items-center justify-center shrink-0" aria-hidden>
              <Icon size={23} />
            </span>
            <div className="min-w-0 flex-1">
              <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
                Routing recipe{category ? ` · ${category.title}` : ""}
              </p>
              <h1 className="text-2xl sm:text-[32px] font-semibold tracking-tight leading-tight">{recipe.title}</h1>
              <p className="text-[15px] text-muted-foreground mt-1 max-w-3xl">{recipe.summary}</p>
              <div className="flex flex-wrap items-center gap-1.5 mt-3">
                {recipe.version && <Badge className="font-mono">v{recipe.version}</Badge>}
                {recipe.dateUpdated && <Badge>Updated {recipe.dateUpdated}</Badge>}
                <Badge className="font-mono">{recipe.entrypoint}</Badge>
                <Badge>{recipe.decisions.length} decisions · {recipe.levels.length} levels</Badge>
                <a href={source} className="inline-flex items-center gap-1 ml-1 text-xs text-muted-foreground hover:text-accent-text transition-colors">
                  <FileText size={12} aria-hidden /> recipes/{recipe.source} <ExternalLink size={10} aria-hidden />
                </a>
              </div>
            </div>
          </div>
        </header>

        <RouterBuilder data={data} initial={initial} />

        <section id="model-card" aria-labelledby="model-card-title" className="mt-10 scroll-mt-20">
          <h2 id="model-card-title" className="text-lg font-semibold tracking-tight pb-2 border-b border-border">About this recipe</h2>
          <Markdown>{recipe.readme}</Markdown>
        </section>

        {recipe.changelog.length > 0 && (
          <section id="changelog" aria-labelledby="changelog-title" className="mt-8 scroll-mt-20">
            <h2 id="changelog-title" className="text-lg font-semibold tracking-tight pb-2 border-b border-border">Changelog</h2>
            <ol className="mt-3 space-y-4">
              {recipe.changelog.map((e) => (
                <li key={`${e.version}-${e.date}`} className="grid sm:grid-cols-[160px_1fr] gap-1 sm:gap-4">
                  <div className="text-[13px]"><span className="font-mono font-semibold">v{e.version}</span> <span className="text-muted-foreground">{e.date}</span></div>
                  <Markdown className="md md-compact">{e.body}</Markdown>
                </li>
              ))}
            </ol>
          </section>
        )}

        <footer className="mt-10 pt-4 border-t border-border text-sm text-muted-foreground flex flex-wrap gap-x-4 gap-y-2">
          {recipe.files.map((f) => (
            <a key={f} href={`${SITE.repo}/blob/main/recipes/${recipe.source}/${f}`} className="font-mono text-[12px] hover:text-foreground transition-colors">{f}</a>
          ))}
          <a href={`${SITE.repo}/edit/main/recipes/${recipe.source}/recipe.yaml`} className="inline-flex items-center gap-1 hover:text-foreground transition-colors ml-auto">
            <Pencil size={12} aria-hidden /> Edit recipe
          </a>
        </footer>
      </main>
    </div>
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
