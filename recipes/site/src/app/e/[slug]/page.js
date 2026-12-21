import { notFound } from "next/navigation";
import Link from "next/link";
import { ExternalLink, FileText } from "lucide-react";
import { loadContent } from "@/lib/content";
import { engineData } from "@/lib/builder-data";
import { modelTree } from "@/lib/catalog";
import { engineSelection } from "@/lib/selection";
import { OG_IMAGE, SITE } from "@/lib/site";
import { Badge } from "@/components/ui";
import { EngineBuilder } from "@/components/EngineBuilder";
import { ModelSidebar } from "@/components/CategorySidebar";
import { Logo, ProviderMark } from "@/components/Logo";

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
  const [org, name] = dm.id.includes("/") ? dm.id.split("/") : [null, dm.id];

  return (
    <div className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:grid lg:grid-cols-[230px_minmax(0,1fr)] lg:gap-8">
      <ModelSidebar providers={modelTree(content)} current={dm.slug} />
      <main className="py-6 min-w-0">
        <nav aria-label="Breadcrumb" className="text-[12px] text-muted-foreground mb-4">
          <Link prefetch={false} href="/engine/" className="hover:text-foreground">Engine mode</Link> <span aria-hidden>/</span>{" "}
          <Link prefetch={false} href={`/engine/?provider=${dm.provider.id}`} className="hover:text-foreground">{dm.provider.name}</Link> <span aria-hidden>/</span>{" "}
          <span>{dm.title}</span>
        </nav>
        <header className="mb-6">
          <div className="flex items-start gap-4">
            <ProviderMark provider={dm.provider} size={44} className="mt-0.5" />
            <div className="min-w-0 flex-1">
              <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">Decision model · {dm.familyTitle}</p>
              <h1 className="text-2xl sm:text-[32px] font-semibold tracking-tight font-mono break-all leading-tight">
                {org && <span className="text-muted-foreground font-normal">{org}/</span>}{name}
              </h1>
              <p className="text-[15px] text-muted-foreground mt-1 max-w-3xl">{dm.description}</p>
              <div className="flex flex-wrap items-center gap-1.5 mt-3">
                {dm.parameters && <Badge className="font-mono">{dm.parameters}</Badge>}
                {dm.memoryGib && <Badge className="font-mono">{dm.memoryGib} GiB</Badge>}
                {dm.precision && <Badge className="font-mono">{dm.precision.toUpperCase()}</Badge>}
                {dm.modalities.map((m) => <Badge key={m}>{m}</Badge>)}
                {dm.spans && <Badge>spans</Badge>}
              </div>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1 mt-3 text-xs">
                <a href={`https://huggingface.co/${dm.id}`} className="inline-flex items-center gap-1.5 text-muted-foreground hover:text-accent-text">
                  <Logo id="huggingface" size={13} /> View on Hugging Face <ExternalLink size={10} aria-hidden />
                </a>
                <a href={`${SITE.repo}/blob/main/recipes/${dm.source}`} className="inline-flex items-center gap-1 text-muted-foreground hover:text-accent-text">
                  <FileText size={12} aria-hidden /> recipes/{dm.source}
                </a>
                {dm.provider.homepage && (
                  <a href={dm.provider.homepage} className="inline-flex items-center gap-1 text-muted-foreground hover:text-accent-text">
                    {dm.provider.name} <ExternalLink size={10} aria-hidden />
                  </a>
                )}
              </div>
            </div>
          </div>
        </header>

        <section aria-labelledby="facts" className="mb-6 rounded-2xl border border-border bg-muted/30 px-4 py-3">
          <h2 id="facts" className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest mb-2">Facts, from the runtime catalog</h2>
          <dl className="grid grid-cols-[max-content_1fr] sm:grid-cols-[max-content_1fr_max-content_1fr] gap-x-6 gap-y-1 text-[13px]">
            {facts.map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="text-muted-foreground">{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          {(dm.records.length > 0 || dm.referencesUrl) && (
            <p className="mt-2 pt-2 border-t border-border text-[12px] text-muted-foreground flex flex-wrap gap-x-3 gap-y-1">
              <span>Records:</span>
              {dm.records.map((r) => (
                <a key={r.source} href={`${SITE.repo}/blob/main/${r.source}`} className="font-mono text-accent-text hover:underline">{r.source.split("/").pop()}</a>
              ))}
              {dm.referencesUrl && <a href={dm.referencesUrl} className="text-accent-text hover:underline">recorded reference answers</a>}
            </p>
          )}
        </section>

        <EngineBuilder data={data} initial={initial} />
      </main>
    </div>
  );
}
