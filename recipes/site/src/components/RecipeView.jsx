import Link from "next/link";
import { ExternalLink, FileText, Pencil } from "lucide-react";
import { connectSummary, routerData } from "@/lib/builder-data";
import { routerSelection } from "@/lib/selection";
import { OG_IMAGE, SITE } from "@/lib/site";
import { Badge } from "@/components/ui";
import { Markdown } from "@/components/Markdown";
import { RouterBuilder } from "@/components/RouterBuilder";
import { RecipeSidebar } from "@/components/RecipeSidebar";
import { recipeIcon } from "@/components/icons";

export function RecipeView({ content, recipe }) {
  const data = routerData(content, recipe);
  const initial = routerSelection(data);
  const Icon = recipeIcon(recipe.id);
  const scenario = content.taxonomy.categories.find((c) => c.id === recipe.category)
    || content.taxonomy.scenarios.find((s) => s.id === recipe.scenario);
  const levels = content.taxonomy.levels.filter((l) => recipe.levels.includes(l.id));
  const source = `${SITE.repo}/tree/main/recipes/${recipe.source}`;
  const harnesses = data.recipe.harnesses.map((id) => data.harnesses[id]);
  const connect = connectSummary(content, recipe);

  return (
    <div className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:grid lg:grid-cols-[220px_minmax(0,1fr)] lg:gap-8">
      <RecipeSidebar recipes={content.recipes} current={recipe.id} />
      <main className="py-6 min-w-0">
        <header className="mb-6">
          <div className="flex items-start gap-4">
            <span className="w-11 h-11 rounded-xl bg-vsr-blue/10 text-vsr-blue-strong dark:text-vsr-blue flex items-center justify-center shrink-0 mt-0.5" aria-hidden>
              <Icon size={22} />
            </span>
            <div className="min-w-0 flex-1">
              <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">Router mode · routing recipe</p>
              <h1 className="text-2xl sm:text-3xl font-bold tracking-tight">{recipe.title}</h1>
              <p className="text-sm text-muted-foreground mt-1 max-w-3xl">{recipe.summary}</p>
              <a href={source} className="inline-flex items-center gap-1 mt-2 text-xs text-muted-foreground hover:text-vsr-blue-strong dark:hover:text-vsr-blue transition-colors">
                <FileText size={12} aria-hidden /> recipes/{recipe.source} <ExternalLink size={10} aria-hidden />
              </a>
            </div>
          </div>
          <div className="flex flex-wrap gap-1.5 mt-4">
            {scenario && <Badge className="text-foreground/80">{scenario.title}</Badge>}
            {recipe.version && <Badge className="font-mono">v{recipe.version}</Badge>}
            {recipe.dateUpdated && <Badge>Updated {recipe.dateUpdated}</Badge>}
            <Badge className="font-mono">{recipe.entrypoint}</Badge>
          </div>
        </header>

        <section aria-labelledby="card-summary" className="mb-6 rounded-xl border border-border bg-muted/30 px-4 py-3">
          <h2 id="card-summary" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest mb-1.5">Model card</h2>
          <p className="text-[14px] leading-relaxed max-w-4xl">{recipe.description}</p>
          <dl className="mt-2 grid sm:grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-[12px]">
            <dt className="text-muted-foreground">Levels</dt>
            <dd className="flex flex-wrap gap-1">{levels.map((l) => <Badge key={l.id} className="text-foreground/80">{l.title}</Badge>)}</dd>
            <dt className="text-muted-foreground">Ladder</dt>
            <dd>{recipe.ladder.length} steps, cheapest first; tool loops hold their step, and an answer that falls short moves one step up</dd>
            {harnesses.length > 0 && (
              <>
                <dt className="text-muted-foreground">Harnesses</dt>
                <dd>
                  {harnesses.map((h, i) => (
                    <span key={h.id}>
                      {i > 0 && ", "}
                      <Link prefetch={false} href={`/harnesses/${h.id}/`} className="underline decoration-foreground/30 hover:text-vsr-blue-strong dark:hover:text-vsr-blue">{h.title}</Link>
                    </span>
                  ))}
                  : one config serves them all
                  {connect && (connect.passed === connect.total
                    ? <>, and connect&apos;s Router check passes for each, with every style</>
                    : <>; connect&apos;s Router check passes {connect.passed} of {connect.total} harness and style pairs so far</>)}
                </dd>
              </>
            )}
          </dl>
          <a href="#model-card" className="inline-block mt-2 text-[12px] text-vsr-blue-strong dark:text-vsr-blue hover:underline">Read the full model card</a>
        </section>

        <RouterBuilder data={data} initial={initial} />

        <section id="model-card" aria-labelledby="model-card-title" className="mt-10 scroll-mt-20">
          <h2 id="model-card-title" className="text-lg font-bold tracking-tight pb-2 border-b border-border">About this recipe</h2>
          <Markdown>{recipe.readme}</Markdown>
        </section>

        {recipe.changelog.length > 0 && (
          <section id="changelog" aria-labelledby="changelog-title" className="mt-8 scroll-mt-20">
            <h2 id="changelog-title" className="text-lg font-bold tracking-tight pb-2 border-b border-border">Changelog</h2>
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
