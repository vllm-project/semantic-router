import { notFound } from "next/navigation";
import { loadContent } from "@/lib/content";
import { engineData } from "@/lib/builder-data";
import { engineSelection } from "@/lib/selection";
import { OG_IMAGE } from "@/lib/site";
import { EngineBuilder } from "@/components/EngineBuilder";
import { Markdown } from "@/components/Markdown";
import { NewMark, PageNav } from "@/components/ui";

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

// A new model stands in its launch picture; the others beside what they're for.
function Head({ dm }) {
  if (!dm.cover) {
    return (
      <header className="wrap grid items-end gap-x-16 gap-y-7 pt-14 sm:pt-20 lg:grid-cols-[minmax(0,1fr)_28rem]">
        <h1 className="flex flex-wrap items-center gap-x-5 gap-y-3 text-[2.375rem] font-semibold leading-[1.02] tracking-[-0.042em] sm:text-display">{dm.title}{dm.isNew && <NewMark size="lg" />}</h1>
        <p className="text-pretty text-lead text-muted-foreground lg:pb-2.5">{dm.description}</p>
      </header>
    );
  }
  return (
    <header className="wrap pt-6 lg:pt-8">
      <div className="relative isolate flex flex-col justify-end overflow-hidden rounded-[28px] bg-[#00011f] p-7 pt-[300px] text-white sm:p-10 sm:pt-[370px] xl:min-h-[480px] xl:p-12">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={dm.cover} alt="" className="absolute right-0 top-0 -z-10 h-[320px] w-auto max-w-none mask-b-from-75% mask-l-from-75% sm:h-[400px] xl:h-full xl:mask-b-from-100%" />
        <span className="flex"><NewMark size="lg" onDark /></span>
        <h1 className="mt-4 text-[2.25rem] font-semibold leading-[1.02] tracking-[-0.042em] sm:text-display">{dm.title}</h1>
        {dm.tagline && <p className="mt-4 text-lead text-white/85">{dm.tagline}</p>}
      </div>
    </header>
  );
}

export default async function EngineRecipePage({ params }) {
  const { slug } = await params;
  const content = loadContent();
  const dm = bySlug(content, slug);
  if (!dm) notFound();
  const data = engineData(content, dm);
  const guides = Object.fromEntries(Object.entries(dm.tensorParallel).map(([format, text]) => [
    format, <Markdown key={format} copyCommands>{text}</Markdown>,
  ]));
  return (
    <main>
      <PageNav label={`${dm.familyTitle} models`} items={[
        { href: "/engine/", title: "All models" },
        ...content.decisionModels.filter((m) => m.family === dm.family).map((m) => ({ href: `/e/${m.slug}/`, title: m.title, current: m.slug === dm.slug })),
      ]} />
      <Head dm={dm} />
      <EngineBuilder data={data} initial={engineSelection(data)} guides={guides} />
    </main>
  );
}
