"use client";
// The site's sections, the current one marked.

import Link from "next/link";
import { usePathname } from "next/navigation";
import { SITE } from "@/lib/site";

const NAV = [
  { href: "/", label: "Router mode", on: (p) => p === "/" || p.startsWith("/r/") },
  { href: "/engine/", label: "Engine mode", on: (p) => p.startsWith("/engine") || p.startsWith("/e/") },
  { href: "/harnesses/", label: "Harnesses", on: (p) => p.startsWith("/harnesses") },
  { href: "/changelog/", label: "Changelog", on: (p) => p.startsWith("/changelog") },
];

export function SiteNav({ className = "" }) {
  const path = usePathname() || "";
  return (
    <nav aria-label="Site" className={`items-center gap-3.5 text-[14px] [scrollbar-width:none] max-sm:justify-between lg:gap-7 lg:text-[15px] ${className}`}>
      {NAV.map((item) => (
        <Link key={item.href} prefetch={false} href={item.href} aria-current={item.on(path) ? "page" : undefined}
          className={`shrink-0 whitespace-nowrap transition-colors hover:text-foreground ${item.on(path) ? "text-foreground" : "text-muted-foreground"}`}>
          {item.label}
        </Link>
      ))}
      {[["Docs", SITE.docs], ["GitHub", SITE.recipesTree]].map(([label, href]) => (
        <a key={label} href={href} className="hidden shrink-0 text-muted-foreground transition-colors hover:text-foreground sm:inline">{label}</a>
      ))}
    </nav>
  );
}
