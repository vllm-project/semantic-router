import { notFound } from "next/navigation";
import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { byId, loadContent } from "@/lib/content";
import { LEVELS, testPath } from "@/lib/support";
import { OG_IMAGE, SITE } from "@/lib/site";
import { Command, PageNav, RunSection, TITLE } from "@/components/ui";
import { Logo } from "@/components/Logo";
import { LevelText, PROTOCOLS, StatusMark } from "@/components/support";

export const dynamicParams = false;

export function generateStaticParams() {
  return loadContent().harnesses.map((h) => ({ harness: h.id }));
}

function describe(h) {
  return `${h.title} with vLLM-SR: ${LEVELS[h.support.level].title}, ${h.support.done} of ${h.support.applicable} checks done, each with its evidence.`;
}

export async function generateMetadata({ params }) {
  const { harness } = await params;
  const h = byId(loadContent().harnesses, harness);
  if (!h) return {};
  return {
    title: `${h.title} support`,
    description: describe(h),
    alternates: { canonical: `/harnesses/${h.id}/` },
    openGraph: { title: `${h.title} support · vLLM-SR Recipes`, description: describe(h), url: `/harnesses/${h.id}/`, images: [OG_IMAGE] },
  };
}

export default async function HarnessPage({ params }) {
  const { harness } = await params;
  const content = loadContent();
  const h = byId(content.harnesses, harness);
  if (!h) notFound();
  const { layers, checks } = content.taxonomy.support;
  const status = Object.fromEntries(h.support.checks.map((s) => [s.id, s]));

  return (
    <main>
      <PageNav label="Harnesses" items={[{ href: "/harnesses/", title: "All agents" }, ...content.harnesses.map((x) => ({ href: `/harnesses/${x.id}/`, title: x.title, current: x.id === h.id }))]} />
      <header className="wrap grid items-end gap-x-16 gap-y-7 pt-14 sm:pt-20 lg:grid-cols-[minmax(0,1fr)_27rem]">
        <div>
          <Logo id={h.id} size={56} />
          <h1 className="mt-7 text-[2.375rem] font-semibold leading-[1.04] tracking-[-0.042em] sm:text-display">{h.title}</h1>
        </div>
        <p className="text-lead text-muted-foreground lg:pb-2">
          <LevelText level={h.support.level} />, {h.support.done} of {h.support.applicable} checks done.
          {[h.vendor && ` By ${h.vendor}`, PROTOCOLS[h.protocol] && `${h.vendor ? ", speaks" : " It speaks"} ${PROTOCOLS[h.protocol]}`].filter(Boolean).join("")}.
        </p>
      </header>

      {h.connect && (
        <RunSection title="Connect it." className="mt-20 lg:mt-28" side={(
          <p className="max-w-sm text-lead text-muted-foreground">With a recipe running, this points {h.title} at the Router and checks it end to end.</p>
        )}>
          <Command code={[h.connect.command, h.connect.then].filter(Boolean).join("\n")} label={`Copy: Connect ${h.title}`} />
          <ul className="mt-6 max-w-[42rem] space-y-2 text-muted-foreground">
            {h.connect.launch && <li><code className="font-mono text-[14px] text-foreground">{h.connect.launch}</code> starts it on the Router for one session, changing none of its settings.</li>}
            {h.connect.undo && <li><code className="font-mono text-[14px] text-foreground">{h.connect.undo}</code> restores its settings exactly.</li>}
            {h.verifiedWith.length > 0 && <li>Tested with {h.verifiedWith.join(", ")}.</li>}
          </ul>
          <p className="mt-8 flex flex-wrap gap-x-8 gap-y-3">
            <Link prefetch={false} href="/#recipes" className="go">Choose a recipe first <ArrowRight size={16} aria-hidden /></Link>
            {h.docs && <a href={h.docs} className="go">Its guide <ArrowRight size={16} aria-hidden /></a>}
          </p>
        </RunSection>
      )}

      <section aria-labelledby="checks" className="wrap py-24 lg:py-32">
        <h2 id="checks" className={TITLE}>The {checks.length} checks.</h2>
        {h.identity && <p className="mt-5 max-w-[46rem] text-pretty text-muted-foreground">{h.identity}</p>}
        {layers.map((layer) => (
          <div key={layer.id} className="mt-14">
            <h3 className="border-b border-border pb-4 text-head font-semibold">{layer.title}</h3>
            <ul>
              {checks.filter((c) => c.layer === layer.id).map((c) => <CheckRow key={c.id} check={c} status={status[c.id]} />)}
            </ul>
          </div>
        ))}
        <p className="mt-12 flex flex-wrap gap-x-8 gap-y-3">
          {h.homepage && <a href={h.homepage} className="go">{h.title} <ArrowRight size={16} aria-hidden /></a>}
          <a href={`${SITE.repo}/blob/main/recipes/${h.source}`} className="go">Its file on GitHub <ArrowRight size={16} aria-hidden /></a>
        </p>
      </section>
    </main>
  );
}

const link = "underline decoration-border-strong underline-offset-4 transition-colors hover:decoration-current";

// A check: what it asks, then how this harness meets it, with the test, the docs and the versions behind it.
function CheckRow({ check, status }) {
  const { test, docs, versions } = status.evidence;
  const path = testPath(test);
  return (
    <li id={`check-${check.id}`} className="grid scroll-mt-24 gap-x-12 gap-y-4 border-b border-border py-7 target:bg-wash lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
      <div className="flex items-start gap-4">
        <StatusMark status={status.status} />
        <div>
          <h4 className="font-semibold">{check.title}</h4>
          {check.description && <p className="mt-1 text-[15px] text-muted-foreground">{check.description}</p>}
        </div>
      </div>
      <div className="space-y-3 pl-10 lg:pl-0">
        {status.note && <p className="text-pretty [overflow-wrap:anywhere]">{status.note}</p>}
        {(test || docs || versions.length > 0) && (
          <dl className="grid grid-cols-[max-content_minmax(0,1fr)] gap-x-5 gap-y-1.5 text-[15px] text-muted-foreground">
            {test && <><dt>Test</dt><dd className="break-all font-mono text-[13.5px] leading-[1.7]">{path ? <a href={`${SITE.repo}/blob/main/${path}`} className={link}>{test}</a> : test}</dd></>}
            {docs && <><dt>Docs</dt><dd className="break-all"><a href={docs} className={link}>{docs.replace(/^https:\/\//, "")}</a></dd></>}
            {versions.length > 0 && <><dt>Versions</dt><dd>{versions.join(", ")}</dd></>}
          </dl>
        )}
      </div>
    </li>
  );
}
