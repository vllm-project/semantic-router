import { notFound } from "next/navigation";
import Link from "next/link";
import { ExternalLink, FileText } from "lucide-react";
import { loadContent } from "@/lib/content";
import { engineData } from "@/lib/builder-data";
import { engineSelection } from "@/lib/selection";
import { OG_IMAGE, SITE } from "@/lib/site";
import { Badge, StatusDot } from "@/components/ui";
import { EngineBuilder } from "@/components/EngineBuilder";

export const dynamicParams = false;

const bySlug = (content, slug) => content.decisionModels.find((dm) => dm.slug === slug) || null;

export function generateStaticParams() {
  return loadContent().decisionModels.map((dm) => ({ slug: dm.slug }));
}

export async function generateMetadata({ params }) {
  const { slug } = await params;
  const dm = bySlug(loadContent(), slug);
  if (!dm) return {};
  return {
    title: `${dm.id} in Engine mode`,
    description: dm.description,
    alternates: { canonical: `/e/${dm.slug}/` },
    openGraph: { title: `${dm.id} · vLLM-SR Engine mode`, description: dm.description, url: `/e/${dm.slug}/`, images: [OG_IMAGE] },
  };
}

export default async function EngineRecipePage({ params }) {
  const { slug } = await params;
  const content = loadContent();
  const dm = bySlug(content, slug);
  if (!dm) notFound();
  const data = engineData(content, dm);
  const initial = engineSelection(data);
  const facts = [
    ["Parameters", dm.parameters],
    ["Device memory", dm.memoryGib ? `${dm.memoryGib} GiB or more` : null],
    ["Precision", dm.precision?.toUpperCase()],
    ["Question types", dm.questionTypes.join(", ")],
    ["Reads", dm.modalities.join(", ")],
    ["Spans", dm.spans === null ? null : dm.spans ? "yes" : "no"],
    ["Revision", dm.revision ? <code key="rev" className="font-mono text-[12px]">{dm.revision}</code> : null],
  ].filter(([, v]) => v);

  return (
    <main className="max-w-[1180px] mx-auto px-4 sm:px-6 py-6">
      <nav aria-label="Breadcrumb" className="text-[12px] text-muted-foreground mb-4">
        <Link prefetch={false} href="/engine/" className="hover:text-foreground">Engine mode</Link> <span aria-hidden>/</span> <span>{dm.title}</span>
      </nav>
      <header className="mb-6">
        <div className="flex items-start gap-4">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src="/brand/vllm-sr-mark.svg" alt="" width={44} height={44} className="mt-0.5 shrink-0" />
          <div className="min-w-0 flex-1">
            <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">Engine mode · decision model</p>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight font-mono break-all">
              <span className="text-muted-foreground font-normal">vllm-sr/</span>{dm.slug}
            </h1>
            <p className="text-sm text-muted-foreground mt-1 max-w-3xl">{dm.description}</p>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 mt-2 text-xs">
              <a href={`https://huggingface.co/${dm.id}`} className="inline-flex items-center gap-1 text-muted-foreground hover:text-vsr-blue-strong dark:hover:text-vsr-blue">
                Model card on Hugging Face <ExternalLink size={10} aria-hidden />
              </a>
              <a href={`${SITE.repo}/blob/main/recipes/${dm.source}`} className="inline-flex items-center gap-1 text-muted-foreground hover:text-vsr-blue-strong dark:hover:text-vsr-blue">
                <FileText size={12} aria-hidden /> recipes/{dm.source}
              </a>
            </div>
          </div>
        </div>
        <div className="flex flex-wrap gap-1.5 mt-4">
          {content.taxonomy.platforms.map((p) => (
            <Badge key={p.id} className={dm.platforms[p.id] === "verified" ? "text-foreground/80" : ""}>
              {dm.platforms[p.id] === "verified" ? <StatusDot status="verified" /> : null}
              {p.title}: {dm.platforms[p.id] === "verified" ? "verified" : "unverified"}
            </Badge>
          ))}
        </div>
      </header>

      <section aria-labelledby="facts" className="mb-6 rounded-xl border border-border bg-muted/30 px-4 py-3">
        <h2 id="facts" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest mb-2">Facts, from the runtime catalog</h2>
        <dl className="grid grid-cols-[max-content_1fr] sm:grid-cols-[max-content_1fr_max-content_1fr] gap-x-6 gap-y-1 text-[13px]">
          {facts.map(([k, v]) => (
            <div key={k} className="contents">
              <dt className="text-muted-foreground">{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
      </section>

      <EngineBuilder data={data} initial={initial} />
    </main>
  );
}
