import Link from "next/link";
import { loadContent } from "@/lib/content";
import { Markdown } from "@/components/Markdown";

export const metadata = {
  title: "Changelog",
  description: "Every routing recipe's changes, newest first.",
};

const day = (date) => new Date(`${date}T00:00:00Z`).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });

export default function ChangelogPage() {
  const content = loadContent();
  const entries = content.recipes
    .flatMap((r) => r.changelog.map((e) => ({ ...e, recipe: r })))
    .sort((a, b) => b.date.localeCompare(a.date) || a.recipe.title.localeCompare(b.recipe.title));
  const byDate = [];
  for (const e of entries) {
    if (byDate.at(-1)?.date !== e.date) byDate.push({ date: e.date, entries: [] });
    byDate.at(-1).entries.push(e);
  }
  return (
    <main className="wrap pb-24 pt-14 sm:pt-20 lg:pb-32">
      <h1 className="text-[2.375rem] font-semibold leading-[1.04] tracking-[-0.042em] sm:text-display">Changelog</h1>
      {byDate.map((d) => (
        <section key={d.date} aria-labelledby={`d-${d.date}`} className="mt-16 grid gap-x-12 gap-y-6 lg:mt-24 lg:grid-cols-[minmax(0,4fr)_minmax(0,9fr)]">
          <h2 id={`d-${d.date}`} className="self-start text-head font-semibold lg:sticky lg:top-28"><time dateTime={d.date}>{day(d.date)}</time></h2>
          <ul className="border-t border-border">
            {d.entries.map((e) => (
              <li key={`${e.recipe.id}-${e.version}`} className="border-b border-border py-7">
                <h3 className="flex items-baseline gap-3 text-head font-semibold">
                  <Link prefetch={false} href={`/r/${e.recipe.id}/#changelog`} className="transition-colors hover:text-accent-text">{e.recipe.title}</Link>
                  <span className="font-mono text-[14px] text-muted-foreground">{e.version}</span>
                </h3>
                <Markdown className="md mt-2 text-muted-foreground">{e.body}</Markdown>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </main>
  );
}
