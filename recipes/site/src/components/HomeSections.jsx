import Link from "next/link";
import { ArrowRight } from "lucide-react";

// A piece of the band, in the color of the level an example goes to.
function Ribbon({ level }) {
  return (
    <svg viewBox="0 0 36 12" width="36" height="12" className="mt-[7px] shrink-0 rounded-[2px]" aria-hidden>
      <rect width="36" height="12" style={{ fill: `var(--lv-${level})` }} />
      {[2.4, 6, 9.6].map((y) => <rect key={y} y={y - (y === 6 ? 0.4 : 0.55)} width="36" height={y === 6 ? 0.8 : 1.1} fill="#fff" opacity={y === 6 ? 0.7 : 0.95} />)}
    </svg>
  );
}

// One end of a recipe's work: an example, and how strong the model is that it goes to.
function End({ end }) {
  if (!end) return <span />;
  return (
    <span className="flex gap-4">
      <Ribbon level={end.level} />
      <span className="text-pretty leading-normal">{end.text}<span className="sr-only"> Goes to the level {end.levelTitle}.</span></span>
    </span>
  );
}

const ROW = "grid gap-x-12 gap-y-6 lg:grid-cols-[minmax(0,4fr)_minmax(0,5fr)_minmax(0,4fr)_24px]";

// Every recipe in two of its own examples: what is hard goes to a strong model, what is small stays on a small one.
export function RecipeIndex({ recipes }) {
  const first = new Set();
  return (
    <div>
      <div className={`${ROW} hidden border-b border-border pb-4 text-small text-muted-foreground lg:grid`} aria-hidden>
        <span /><span className="pl-[52px]">Goes to a strong model</span><span className="pl-[52px]">Stays on a small one</span><span />
      </div>
      <ul>
        {recipes.map((r) => {
          // The category's old anchor (/#business) leads to its first recipe.
          const anchor = first.has(r.category) ? undefined : r.category;
          first.add(r.category);
          return (
            <li key={r.id} id={anchor} className="scroll-mt-20 border-b border-border">
              <Link prefetch={false} href={`/r/${r.id}/`} className={`${ROW} group relative -mx-5 rounded-2xl px-5 py-8 transition-colors hover:bg-muted`}>
                <span className="flex flex-col gap-1.5">
                  <span className="text-head font-semibold">{r.title}</span>
                  <span className="max-w-[19rem] text-muted-foreground">{r.field}</span>
                </span>
                <End end={r.hard} />
                <End end={r.small} />
                <ArrowRight size={20} className="absolute right-5 top-9 text-muted-foreground transition-transform group-hover:translate-x-1 group-hover:text-accent-text lg:static lg:mt-1.5" aria-hidden />
              </Link>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
