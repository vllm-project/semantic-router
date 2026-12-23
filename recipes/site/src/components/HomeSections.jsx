import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { Logo } from "@/components/Logo";
import { StatusDot } from "@/components/ui";
import { categoryIcon, recipeIcon } from "@/components/icons";
import { LOGOS } from "@/lib/logos";

function SectionTitle({ id, children, aside }) {
  return (
    <div className="flex items-baseline gap-3 mb-3">
      <h2 id={id} className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest">{children}</h2>
      {aside}
    </div>
  );
}

function Marks({ marks, size = 16 }) {
  return (
    <span className="flex items-center -space-x-1">
      {marks.slice(0, 4).map((id) => (
        <span key={id} title={LOGOS[id]?.title} className="w-6 h-6 rounded-full bg-background ring-1 ring-border flex items-center justify-center text-foreground">
          <Logo id={id} size={size - 4} />
        </span>
      ))}
    </span>
  );
}

export function FeaturedRecipes({ recipes }) {
  return (
    <section aria-labelledby="featured">
      <SectionTitle id="featured">Featured</SectionTitle>
      <ul className="grid gap-3 md:grid-cols-3">
        {recipes.map((r) => {
          const Icon = recipeIcon(r.id);
          return (
            <li key={r.id}>
              <Link
                prefetch={false}
                href={`/r/${r.id}/`}
                className="group h-full rounded-2xl border border-border bg-card p-5 flex flex-col gap-4 hover:border-vsr-blue/50 hover:shadow-lg hover:shadow-vsr-blue/5 transition-all"
              >
                <div className="flex items-start gap-3">
                  <span className="w-10 h-10 rounded-xl bg-vsr-blue/10 text-accent-text flex items-center justify-center shrink-0" aria-hidden>
                    <Icon size={19} />
                  </span>
                  <div className="min-w-0 flex-1">
                    <h3 className="font-semibold text-base leading-tight group-hover:text-accent-text transition-colors">{r.title}</h3>
                    <p className="text-[12px] text-muted-foreground mt-0.5">{r.categoryTitle}{r.version && <> · <span className="font-mono">v{r.version}</span></>}</p>
                  </div>
                  <ArrowRight size={15} className="text-muted-foreground/60 group-hover:text-accent-text group-hover:translate-x-0.5 transition-all mt-1" aria-hidden />
                </div>
                <p className="text-[13.5px] text-muted-foreground leading-relaxed line-clamp-2">{r.summary}</p>
                <div className="mt-auto flex items-center gap-3 text-[12px] text-muted-foreground">
                  <Marks marks={r.marks} />
                  <span>{r.defaultPack}</span>
                  <span className="ml-auto">{r.decisions} decisions · {r.levels} levels</span>
                </div>
              </Link>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

export function CategoryGrid({ categories }) {
  return (
    <section aria-labelledby="by-category">
      <SectionTitle id="by-category">Browse by category</SectionTitle>
      <ul className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        {categories.map((c) => {
          const Icon = categoryIcon(c.id);
          return (
            <li key={c.id} id={c.id} className="rounded-2xl border border-border bg-card p-4 scroll-mt-20">
              <div className="flex items-center gap-2.5 mb-3">
                <span className="w-8 h-8 rounded-lg bg-muted text-foreground/80 flex items-center justify-center" aria-hidden><Icon size={16} /></span>
                <h3 className="font-semibold text-[14px]">{c.title}</h3>
                <span className="ml-auto text-[12px] tabular-nums text-muted-foreground">{c.recipes.length}</span>
              </div>
              <ul className="space-y-0.5">
                {c.recipes.map((r) => {
                  const RIcon = recipeIcon(r.id);
                  return (
                    <li key={r.id}>
                      <Link prefetch={false} href={`/r/${r.id}/`} className="group flex items-center gap-2 rounded-lg px-2 py-1.5 -mx-2 hover:bg-muted/70 transition-colors">
                        <RIcon size={14} className="text-muted-foreground group-hover:text-accent-text shrink-0" aria-hidden />
                        <span className="text-[13px] font-medium truncate">{r.title}</span>
                        {r.connectVerified && <StatusDot status="verified" className="ml-auto" title="connect's checks pass" />}
                      </Link>
                    </li>
                  );
                })}
              </ul>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

export function WorksWith({ harnesses }) {
  return (
    <section aria-labelledby="works-with">
      <SectionTitle
        id="works-with"
        aside={<Link prefetch={false} href="/harnesses/" className="text-[12px] text-accent-text hover:underline">Support matrix</Link>}
      >
        Works with
      </SectionTitle>
      <ul className="flex flex-wrap gap-2">
        {harnesses.map((h) => (
          <li key={h.id}>
            <Link
              prefetch={false}
              href={`/harnesses/${h.id}/`}
              className="inline-flex items-center gap-2 rounded-xl border border-border bg-card px-3 py-2 text-[13px] font-medium hover:border-vsr-blue/50 transition-colors"
            >
              <Logo id={h.id} size={18} />
              {h.title}
              {h.level === "preview" && <span className="text-[11px] text-warn">Preview</span>}
            </Link>
          </li>
        ))}
      </ul>
    </section>
  );
}
