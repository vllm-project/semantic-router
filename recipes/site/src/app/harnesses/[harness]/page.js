import { notFound } from "next/navigation";
import Link from "next/link";
import { ExternalLink, FileText } from "lucide-react";
import { byId, loadContent } from "@/lib/content";
import { LEVELS, testPath } from "@/lib/support";
import { OG_IMAGE, SITE } from "@/lib/site";
import { CommandCard } from "@/components/ui";
import { Logo } from "@/components/Logo";
import { LevelBadge, PROTOCOLS, StatusMark } from "@/components/support";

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

const linkStyle = "inline-flex items-center gap-1 text-muted-foreground hover:text-vsr-blue-strong dark:hover:text-vsr-blue";

export default async function HarnessPage({ params }) {
  const { harness } = await params;
  const content = loadContent();
  const h = byId(content.harnesses, harness);
  if (!h) notFound();
  const { layers, checks } = content.taxonomy.support;
  const status = Object.fromEntries(h.support.checks.map((s) => [s.id, s]));
  const open = checks.filter((c) => status[c.id].status === "open");

  return (
    <main className="max-w-[920px] mx-auto px-4 sm:px-6 py-6">
      <nav aria-label="Breadcrumb" className="text-[12px] text-muted-foreground mb-4">
        <Link prefetch={false} href="/harnesses/" className="hover:text-foreground">Harness support</Link> <span aria-hidden>/</span> <span>{h.title}</span>
      </nav>
      <header>
        <div className="flex flex-wrap items-center gap-3">
          <Logo id={h.id} size={32} />
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight">{h.title}</h1>
          <LevelBadge level={h.support.level} className="text-[12px]" />
        </div>
        <p className="text-sm text-muted-foreground mt-1">
          {[h.vendor, PROTOCOLS[h.protocol] && `speaks ${PROTOCOLS[h.protocol]}`, `${h.support.done} of ${h.support.applicable} checks done`].filter(Boolean).join(" · ")}
        </p>
        {h.identity && <p className="text-[14px] mt-3 max-w-3xl">{h.identity}</p>}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 mt-3 text-xs">
          {h.docs && <a href={h.docs} className={linkStyle}>Harness guide <ExternalLink size={10} aria-hidden /></a>}
          {h.homepage && <a href={h.homepage} className={linkStyle}>{h.title} <ExternalLink size={10} aria-hidden /></a>}
          <a href={`${SITE.repo}/blob/main/recipes/${h.source}`} className={linkStyle}><FileText size={12} aria-hidden /> recipes/{h.source}</a>
        </div>
        {h.verifiedWith.length > 0 && (
          <p className="text-[12px] text-muted-foreground mt-2">Tested with {h.verifiedWith.join(", ")}.</p>
        )}
      </header>

      {h.connect && (
        <section aria-labelledby="connect" className="mt-8">
          <h2 id="connect" className="text-lg font-semibold tracking-tight">Connect it</h2>
          <p className="text-[13px] text-muted-foreground mt-1 mb-3">
            With a recipe running, this points {h.title} at the Router and checks it end to end. Each{" "}
            <Link prefetch={false} href="/" className="underline hover:text-vsr-blue-strong dark:hover:text-vsr-blue">recipe&apos;s page</Link>{" "}
            gives the whole sequence.
          </p>
          <CommandCard code={[h.connect.command, h.connect.then].filter(Boolean).join("\n")} />
          {(h.connect.launch || h.connect.undo) && (
            <ul className="text-[12px] text-muted-foreground space-y-0.5 mt-2">
              {h.connect.launch && <li><code className="font-mono">{h.connect.launch}</code> starts it on the Router for one session, changing none of its settings.</li>}
              {h.connect.undo && <li><code className="font-mono">{h.connect.undo}</code> restores its settings exactly.</li>}
            </ul>
          )}
        </section>
      )}

      {open.length > 0 && (
        <section aria-labelledby="open" className="mt-8 rounded-xl border border-amber-700/30 dark:border-amber-400/30 px-4 py-3">
          <h2 id="open" className="text-[11px] font-semibold uppercase tracking-widest text-amber-700 dark:text-amber-400">Open checks</h2>
          <ul className="mt-1.5 text-[13px] space-y-0.5">
            {open.map((c) => (
              <li key={c.id}>
                <a href={`#check-${c.id}`} className="hover:underline"><span className="tabular-nums text-muted-foreground mr-1">{c.number}.</span>{c.title}</a>
                {status[c.id].note && <span className="text-muted-foreground">: {status[c.id].note}</span>}
              </li>
            ))}
          </ul>
        </section>
      )}

      <section aria-labelledby="checks" className="mt-8">
        <h2 id="checks" className="text-lg font-semibold tracking-tight">The {checks.length} checks</h2>
        {layers.map((layer) => (
          <div key={layer.id} className="mt-5">
            <h3 className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">{layer.title}</h3>
            {layer.summary && <p className="text-[12px] text-muted-foreground mt-0.5">{layer.summary}</p>}
            <ul className="mt-2 divide-y divide-border rounded-xl border border-border">
              {checks.filter((c) => c.layer === layer.id).map((c) => (
                <Check key={c.id} check={c} status={status[c.id]} />
              ))}
            </ul>
          </div>
        ))}
      </section>
    </main>
  );
}

function Check({ check, status }) {
  const { test, docs, versions } = status.evidence;
  const path = testPath(test);
  return (
    <li id={`check-${check.id}`} className="px-4 py-3 scroll-mt-20">
      <div className="flex items-start justify-between gap-3">
        <h4 className="font-medium text-[14px]"><span className="tabular-nums text-muted-foreground mr-1">{check.number}.</span>{check.title}</h4>
        <StatusMark status={status.status} showLabel />
      </div>
      {check.description && <p className="text-[13px] text-muted-foreground mt-0.5">{check.description}</p>}
      {status.note && <p className="text-[13px] mt-1.5">{status.note}</p>}
      {(test || docs || versions.length > 0) && (
        <dl className="grid grid-cols-[max-content_1fr] gap-x-3 gap-y-0.5 text-[12px] mt-2">
          {test && (
            <>
              <dt className="text-muted-foreground">Test</dt>
              <dd className="min-w-0 break-all font-mono">
                {path ? <a href={`${SITE.repo}/blob/main/${path}`} className="underline hover:text-vsr-blue-strong dark:hover:text-vsr-blue">{test}</a> : test}
              </dd>
            </>
          )}
          {docs && (
            <>
              <dt className="text-muted-foreground">Docs</dt>
              <dd className="min-w-0 break-all"><a href={docs} className="underline hover:text-vsr-blue-strong dark:hover:text-vsr-blue">{docs.replace(/^https:\/\//, "")}</a></dd>
            </>
          )}
          {versions.length > 0 && (
            <>
              <dt className="text-muted-foreground">Versions</dt>
              <dd>{versions.join(", ")}</dd>
            </>
          )}
        </dl>
      )}
    </li>
  );
}
