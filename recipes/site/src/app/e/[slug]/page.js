import { notFound } from "next/navigation";
import Link from "next/link";
import { loadContent } from "@/lib/content";
import { engineData } from "@/lib/builder-data";
import { modelTree } from "@/lib/catalog";
import { engineSelection } from "@/lib/selection";
import { OG_IMAGE } from "@/lib/site";
import { EngineBuilder } from "@/components/EngineBuilder";
import { ModelSidebar } from "@/components/CategorySidebar";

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

  return (
    <div className="max-w-[1480px] mx-auto px-4 sm:px-6 lg:grid lg:grid-cols-[230px_minmax(0,1fr)] lg:gap-8">
      <ModelSidebar providers={modelTree(content)} current={dm.slug} />
      <main className="py-6 min-w-0">
        <nav aria-label="Breadcrumb" className="text-[12px] text-muted-foreground mb-4">
          <Link prefetch={false} href="/engine/" className="hover:text-foreground">Engine mode</Link> <span aria-hidden>/</span>{" "}
          <Link prefetch={false} href={`/engine/?provider=${dm.provider.id}`} className="hover:text-foreground">{dm.provider.name}</Link> <span aria-hidden>/</span>{" "}
          <span>{dm.title}</span>
        </nav>
        <EngineBuilder data={data} initial={initial} />
      </main>
    </div>
  );
}
