import Link from "next/link";
import { loadContent } from "@/lib/content";
import { Markdown } from "@/components/Markdown";

export const metadata = {
  title: "Changelog",
  description: "Every routing recipe's changes, newest first.",
};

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
    <main className="max-w-3xl mx-auto px-4 sm:px-6 py-8">
      <h1 className="text-xl font-semibold tracking-tight">Changelog</h1>
      <p className="text-sm text-muted-foreground mt-1">
        {entries.length} {entries.length === 1 ? "change" : "changes"} to the routing recipes, newest first, from each recipe&apos;s CHANGELOG.md.
      </p>
      {byDate.map((day) => (
        <section key={day.date} aria-labelledby={`d-${day.date}`} className="mt-8">
          <h2 id={`d-${day.date}`} className="text-sm font-semibold text-muted-foreground pb-2 border-b border-border">
            <time dateTime={day.date}>{day.date}</time>
          </h2>
          <ul className="divide-y divide-border">
            {day.entries.map((e) => (
              <li key={`${e.recipe.id}-${e.version}`} className="py-3">
                <div className="text-[14px]">
                  <Link prefetch={false} href={`/r/${e.recipe.id}/#changelog`} className="font-medium hover:text-vsr-blue-strong dark:hover:text-vsr-blue">{e.recipe.title}</Link>
                  <span className="font-mono text-[12px] text-muted-foreground ml-2">v{e.version}</span>
                </div>
                <Markdown className="md md-compact text-muted-foreground mt-1">{e.body}</Markdown>
              </li>
            ))}
          </ul>
        </section>
      ))}
    </main>
  );
}
