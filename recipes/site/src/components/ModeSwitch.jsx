import Link from "next/link";
import { Cpu, Route } from "lucide-react";

const MODES = [
  { id: "router", href: "/", label: "Router mode", hint: "Route an agent's traffic", Icon: Route },
  { id: "engine", href: "/engine/", label: "Engine mode", hint: "Serve a decision model", Icon: Cpu },
];

export function ModeSwitch({ current }) {
  return (
    <nav aria-label="Mode" className="inline-flex rounded-xl border border-border bg-muted/50 p-1 gap-1">
      {MODES.map(({ id, href, label, hint, Icon }) => {
        const active = id === current;
        return (
          <Link
            prefetch={false}
            key={id}
            href={href}
            aria-current={active ? "page" : undefined}
            className={`inline-flex items-center gap-2 rounded-lg px-3 py-1.5 text-[13px] transition-colors ${active ? "bg-background shadow-sm text-foreground font-semibold dark:bg-card ring-1 ring-border" : "text-muted-foreground hover:text-foreground"}`}
          >
            <Icon size={14} aria-hidden className={active ? "text-accent-text" : ""} />
            {label}
            <span className="hidden md:inline lg:hidden xl:inline text-[11px] font-normal text-muted-foreground">· {hint}</span>
          </Link>
        );
      })}
    </nav>
  );
}
