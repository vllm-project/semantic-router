import Link from "next/link";
import { loadContent } from "@/lib/content";
import { supportMatrix } from "@/lib/catalog";
import { LEVELS } from "@/lib/support";
import { OG_IMAGE, SITE } from "@/lib/site";
import { LevelBadge, PROTOCOLS, StatusMark } from "@/components/support";
import { Logo } from "@/components/Logo";

const description = "Which agent harnesses vLLM-SR supports, and the checks each one passes, from connecting it in one command to a real session replayed in CI.";

export const metadata = {
  title: "Harness support",
  description,
  alternates: { canonical: "/harnesses/" },
  openGraph: { title: "Harness support · vLLM-SR Recipes", description, url: "/harnesses/", images: [OG_IMAGE] },
};

export default function HarnessesPage() {
  const content = loadContent();
  const matrix = supportMatrix(content);
  const total = content.taxonomy.support.checks.length;
  const titles = Object.fromEntries(matrix.harnesses.map((h) => [h.id, h.title]));
  return (
    <main className="max-w-[1180px] mx-auto px-4 sm:px-6 py-8">
      <header className="max-w-3xl">
        <h1 className="text-2xl sm:text-3xl font-bold tracking-tight">Harness support</h1>
        <p className="text-[15px] text-muted-foreground mt-2 leading-relaxed">
          Supporting a harness is one contract of {total} checks: it connects in one command and checks itself, the Router knows its
          sessions, subagents and housekeeping calls, its API reaches any backend, and every recipe passes with it. Each check names
          its evidence: a test, a docs section and the versions tested. The{" "}
          <a href={SITE.harnessSupportDocs} className="text-accent-text underline underline-offset-2">Agent harness support</a>{" "}
          docs define the checks and how a harness is added.
        </p>
        <dl className="grid sm:grid-cols-2 gap-3 mt-5 text-[13px]">
          {Object.entries(LEVELS).map(([id, level]) => (
            <div key={id} className="rounded-lg border border-border px-3 py-2.5">
              <dt><LevelBadge level={id} /></dt>
              <dd className="text-muted-foreground mt-1.5">{level.summary}</dd>
            </div>
          ))}
        </dl>
      </header>

      {matrix.harnesses.length === 0 ? (
        <p className="mt-8 text-[14px] text-muted-foreground">No harness has reached Preview yet.</p>
      ) : (
        <>
          <section aria-labelledby="harnesses" className="mt-8">
            <h2 id="harnesses" className="sr-only">Harnesses</h2>
            <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {matrix.harnesses.map((h) => (
                <li key={h.id}>
                  <Link
                    prefetch={false}
                    href={`/harnesses/${h.id}/`}
                    className="block h-full rounded-xl border border-border bg-card px-4 py-3 hover:border-vsr-blue/60 transition-colors"
                  >
                    <span className="flex items-start justify-between gap-2">
                      <span className="inline-flex items-center gap-2 font-semibold"><Logo id={h.id} size={18} />{h.title}</span>
                      <LevelBadge level={h.level} />
                    </span>
                    <span className="block text-[12px] text-muted-foreground mt-1">
                      {[h.vendor, PROTOCOLS[h.protocol]].filter(Boolean).join(" · ")}
                    </span>
                    <span className="block text-[12px] mt-2">
                      <span className="font-medium tabular-nums">{h.done} of {h.applicable}</span> checks done
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          </section>

          <section aria-labelledby="checks" className="mt-10">
            <h2 id="checks" className="text-lg font-semibold tracking-tight">The checks</h2>
            <div role="region" aria-labelledby="checks" tabIndex={0} className="mt-3 overflow-x-auto rounded-xl border border-border">
              <table className="w-full min-w-[44rem] table-fixed text-[13px] border-collapse">
                <thead>
                  <tr className="border-b border-border">
                    <th scope="col" className="sticky left-0 z-10 bg-background text-left font-semibold px-3 py-2.5 w-44 lg:w-64">Check</th>
                    {matrix.harnesses.map((h) => (
                      <th key={h.id} scope="col" className="text-left font-semibold px-3 py-2.5 align-bottom">
                        <Link prefetch={false} href={`/harnesses/${h.id}/`} className="inline-flex items-center gap-1.5 hover:text-accent-text"><Logo id={h.id} size={14} />{h.title}</Link>
                        <span className="block mt-1"><LevelBadge level={h.level} /></span>
                      </th>
                    ))}
                  </tr>
                </thead>
                {matrix.layers.map((layer) => (
                  <tbody key={layer.id}>
                    <tr className="bg-muted/50 border-t border-border">
                      <th scope="rowgroup" colSpan={matrix.harnesses.length + 1} className="text-left font-normal px-3 py-2">
                        <span className="sticky left-3">
                          <span className="text-[11px] font-semibold uppercase tracking-wider">{layer.title}</span>
                          {layer.summary && <span className="text-[12px] text-muted-foreground ml-2">{layer.summary}</span>}
                        </span>
                      </th>
                    </tr>
                    {layer.checks.map((c) => (
                      <tr key={c.id} className="border-t border-border align-top">
                        <th scope="row" className="sticky left-0 z-10 bg-background text-left font-medium px-3 py-2.5">
                          <span className="text-muted-foreground tabular-nums mr-1">{c.number}.</span>{c.title}
                          {c.description && <span className="hidden md:block text-[12px] font-normal text-muted-foreground leading-snug mt-0.5">{c.description}</span>}
                        </th>
                        {c.cells.map((cell) => (
                          <td key={cell.harness} className="px-3 py-2.5">
                            <Link prefetch={false} href={`/harnesses/${cell.harness}/#check-${c.id}`} className="block rounded hover:bg-muted/60 -m-1 p-1">
                              <span className="sr-only">{titles[cell.harness]}, {c.title}: </span>
                              <StatusMark status={cell.status} />
                              {cell.note && <span className="hidden lg:line-clamp-2 text-[12px] text-muted-foreground leading-snug mt-0.5 [overflow-wrap:anywhere]">{cell.note}</span>}
                            </Link>
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                ))}
              </table>
            </div>
            <p className="text-[12px] text-muted-foreground mt-3">
              Generated from{" "}
              <a href={`${SITE.recipesTree}/harnesses`} className="font-mono underline hover:text-vsr-blue-strong dark:hover:text-vsr-blue">recipes/harnesses</a>.
              Each cell opens that check on the harness&apos;s page, with its full note and evidence.
            </p>
          </section>
        </>
      )}
    </main>
  );
}
