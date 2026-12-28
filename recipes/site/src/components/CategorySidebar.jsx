"use client";
// After vllm-project/recipes' ModelSidebar.jsx (Apache-2.0): collapsible groups, the current one
// open. Rewritten for this site's categories of routing recipes, and decision models by provider.

import { useState } from "react";
import Link from "next/link";
import { ChevronRight } from "lucide-react";
import { categoryIcon, recipeIcon } from "@/components/icons";
import { ProviderMark } from "@/components/Logo";
import { NewMark } from "@/components/ui";

function Group({ id, title, icon, count, open, onToggle, children }) {
  return (
    <li>
      <button
        type="button"
        aria-expanded={open}
        aria-controls={`side-${id}`}
        onClick={onToggle}
        className="w-full flex items-center gap-2 rounded-lg px-2 py-1.5 text-[13px] font-medium text-foreground/85 hover:text-foreground hover:bg-muted/60 transition-colors"
      >
        {icon}
        <span className="flex-1 text-left truncate">{title}</span>
        <span className="text-[11px] tabular-nums text-muted-foreground">{count}</span>
        <ChevronRight size={12} className={`text-muted-foreground/70 transition-transform duration-200 ${open ? "rotate-90" : ""}`} aria-hidden />
      </button>
      {open && <ul id={`side-${id}`} className="ml-[15px] border-l border-border pl-2 py-0.5 space-y-px">{children}</ul>}
    </li>
  );
}

function Item({ href, active, children }) {
  return (
    <li>
      <Link
        prefetch={false}
        href={href}
        aria-current={active ? "page" : undefined}
        className={`flex items-center gap-1.5 rounded-md px-2 py-1.5 text-[12.5px] transition-colors ${active ? "bg-vsr-blue/10 text-foreground font-semibold" : "text-muted-foreground hover:text-foreground hover:bg-muted/50"}`}
      >
        {children}
      </Link>
    </li>
  );
}

export function CategorySidebar({ categories, current }) {
  const currentCategory = categories.find((c) => c.recipes.some((r) => r.id === current))?.id;
  const [open, setOpen] = useState(() => new Set([currentCategory]));
  const toggle = (id) => setOpen((s) => {
    const next = new Set(s);
    if (next.has(id)) next.delete(id); else next.add(id);
    return next;
  });
  return (
    <nav aria-label="Routing recipes by category" className="hidden lg:block sticky top-[4.5rem] self-start max-h-[calc(100vh-5.5rem)] overflow-y-auto pr-2 py-6">
      <div className="text-[10px] font-semibold text-muted-foreground uppercase tracking-widest mb-2 px-2">Routing recipes</div>
      <ul className="space-y-0.5">
        {categories.map((c) => {
          const Icon = categoryIcon(c.id);
          return (
            <Group key={c.id} id={c.id} title={c.title} count={c.recipes.length} open={open.has(c.id)} onToggle={() => toggle(c.id)}
              icon={<Icon size={14} className="text-muted-foreground" aria-hidden />}>
              {c.recipes.map((r) => {
                const RIcon = recipeIcon(r.id);
                return (
                  <Item key={r.id} href={`/r/${r.id}/`} active={r.id === current}>
                    <RIcon size={13} className={r.id === current ? "text-accent-text" : ""} aria-hidden />
                    <span className="truncate">{r.title}</span>
                  </Item>
                );
              })}
            </Group>
          );
        })}
      </ul>
    </nav>
  );
}

// Engine mode: decision models by provider, then family.
export function ModelSidebar({ providers, current }) {
  const currentProvider = providers.find((p) => p.models.some((m) => m.slug === current))?.id;
  const [open, setOpen] = useState(() => new Set([currentProvider]));
  const toggle = (id) => setOpen((s) => {
    const next = new Set(s);
    if (next.has(id)) next.delete(id); else next.add(id);
    return next;
  });
  return (
    <nav aria-label="Decision models by provider" className="hidden lg:block sticky top-[4.5rem] self-start max-h-[calc(100vh-5.5rem)] overflow-y-auto pr-2 py-6">
      <div className="text-[10px] font-semibold text-muted-foreground uppercase tracking-widest mb-2 px-2">Decision models</div>
      <ul className="space-y-0.5">
        {providers.map((p) => (
          <Group key={p.id} id={p.id} title={p.name} count={p.models.length} open={open.has(p.id)} onToggle={() => toggle(p.id)}
            icon={<ProviderMark provider={p} size={16} />}>
            {p.families.map((f) => (
              <li key={f.id}>
                <div className="px-2 pt-2 pb-0.5 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">{f.title}</div>
                <ul className="space-y-px">
                  {f.models.map((m) => (
                    <Item key={m.slug} href={`/e/${m.slug}/`} active={m.slug === current}>
                      <span className="font-mono text-[12px] truncate">{m.slug}</span>
                      {m.isNew && <NewMark size="sm" />}
                      {m.parameters && <span className="ml-auto text-[10.5px] font-mono text-muted-foreground">{m.parameters}</span>}
                    </Item>
                  ))}
                </ul>
              </li>
            ))}
          </Group>
        ))}
      </ul>
    </nav>
  );
}
