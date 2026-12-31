import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { loadContent } from "@/lib/content";
import { supportMatrix } from "@/lib/catalog";
import { LEVELS } from "@/lib/support";
import { OG_IMAGE, SITE } from "@/lib/site";
import { LevelText, StatusMark } from "@/components/support";
import { Logo } from "@/components/Logo";

const description = "Which agent harnesses vLLM-SR supports, and the checks each one passes, from connecting it in one command to a real session replayed in CI.";

export const metadata = {
  title: "Harness support",
  description,
  alternates: { canonical: "/harnesses/" },
  openGraph: { title: "Harness support · vLLM-SR Recipes", description, url: "/harnesses/", images: [OG_IMAGE] },
};

const COUNT = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"];

export default function HarnessesPage() {
  const content = loadContent();
  const matrix = supportMatrix(content);
  const total = content.taxonomy.support.checks.length;
  const n = matrix.harnesses.length;
  return (
    <main className="wrap pb-24 pt-14 sm:pt-20 lg:pb-32">
      <div className="grid items-end gap-x-16 gap-y-7 xl:grid-cols-[minmax(0,1fr)_27rem]">
        <h1 className="text-[2.375rem] font-semibold leading-[1.04] tracking-[-0.042em] sm:text-display">{COUNT[n] || n} agents,<br />checked end to end.</h1>
        <p className="text-pretty max-w-3xl text-lead text-muted-foreground xl:pb-2">
          One contract of {total} checks: it connects in one command, the Router knows its sessions, its API reaches any backend, and every recipe passes with it.
        </p>
      </div>

      {n > 0 && (
        <div className="mt-16 lg:mt-24">
          <h2 id="checks" className="sr-only">The checks</h2>
          <div role="region" aria-labelledby="checks" tabIndex={0} className="relative -mx-5 overflow-x-auto px-5 sm:mx-0 sm:px-0">
            <table className="w-full table-fixed border-collapse sm:min-w-[46rem]">
              <thead>
                <tr>
                  <td className="w-[6.75rem] sm:w-[13rem] lg:w-[24rem]" />
                  {matrix.harnesses.map((h) => (
                    <th key={h.id} scope="col" className="pb-3 text-left align-top font-normal">
                      <Link prefetch={false} href={`/harnesses/${h.id}/`} className="group flex flex-col gap-3">
                        <Logo id={h.id} size={26} />
                        <span className="text-[15px] font-semibold leading-tight group-hover:text-accent-text max-sm:sr-only">{h.title}</span>
                      </Link>
                    </th>
                  ))}
                </tr>
              </thead>
              {matrix.layers.map((layer) => (
                <tbody key={layer.id}>
                  <tr>
                    <th scope="rowgroup" colSpan={n + 1} className="pb-3 pt-9 text-left text-head font-semibold">{layer.title}</th>
                  </tr>
                  {layer.checks.map((c) => (
                    <tr key={c.id} className="border-t border-border">
                      <th scope="row" className="py-4 pr-2 text-left align-top font-medium leading-snug max-sm:text-[14px] sm:pr-10 sm:leading-normal">
                        {c.title}
                        {c.description && <span className="mt-0.5 hidden text-[15px] font-normal text-muted-foreground lg:block">{c.description}</span>}
                      </th>
                      {c.cells.map((cell) => (
                        <td key={cell.harness} className="py-4 align-top">
                          <Link prefetch={false} href={`/harnesses/${cell.harness}/#check-${c.id}`} title={cell.note || undefined} className="inline-block rounded-full">
                            <span className="sr-only">{matrix.harnesses.find((h) => h.id === cell.harness).title}, {c.title}: </span>
                            <StatusMark status={cell.status} />
                          </Link>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              ))}
              <tbody>
                <tr className="border-t border-border-strong">
                  <th scope="row" className="pt-6 text-left align-top text-head font-semibold max-sm:text-base">Together</th>
                  {matrix.harnesses.map((h) => (
                    <td key={h.id} className="pt-6 align-top text-[15px]">
                      <span className="block font-semibold tabular-nums max-sm:text-[12px]">{h.done}<span className="max-sm:hidden"> of </span><span className="sm:hidden">/</span>{h.applicable}</span>
                      <span className="max-sm:sr-only"><LevelText level={h.level} /></span>
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
          <div className="mt-16 grid gap-x-16 gap-y-8 border-t border-border pt-8 text-muted-foreground lg:grid-cols-2">
            <ul className="space-y-2">
              {Object.entries(LEVELS).map(([id, level]) => <li key={id}><LevelText level={id} />: {level.summary}</li>)}
              <li>Every mark opens its check, with its note, its test and the versions tested.</li>
            </ul>
            <p className="flex flex-wrap gap-x-8 gap-y-3 lg:justify-end">
              <a href={SITE.harnessSupportDocs} className="go self-start">How the checks are defined <ArrowRight size={16} aria-hidden /></a>
              <a href={`${SITE.recipesTree}/harnesses`} className="go self-start">On GitHub <ArrowRight size={16} aria-hidden /></a>
            </p>
          </div>
        </div>
      )}
    </main>
  );
}
