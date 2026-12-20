import Link from "next/link";
import { recipeIcon } from "@/components/icons";

export function RecipeSidebar({ recipes, current }) {
  return (
    <nav aria-label="Routing recipes" className="hidden lg:block sticky top-20 self-start max-h-[calc(100vh-6rem)] overflow-y-auto pr-2">
      <div className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest mb-2 px-2">Routing recipes</div>
      <ul className="space-y-0.5">
        {recipes.map((r) => {
          const Icon = recipeIcon(r.id);
          const active = r.id === current;
          return (
            <li key={r.id}>
              <Link prefetch={false}
                href={`/r/${r.id}/`}
                aria-current={active ? "page" : undefined}
                className={`flex items-center gap-2 rounded-md px-2 py-1.5 text-[13px] transition-colors ${active ? "bg-vsr-blue/10 text-foreground font-medium" : "text-muted-foreground hover:text-foreground hover:bg-muted/50"}`}
              >
                <Icon size={14} className={active ? "text-vsr-blue-strong dark:text-vsr-blue" : ""} aria-hidden />
                {r.title}
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}
