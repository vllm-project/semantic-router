"use client";
// The header search, after vllm-project/recipes' SearchBox.jsx (Apache-2.0): ⌘K or / focuses it,
// the arrow keys move through the results and Enter opens one. Rewritten as an ARIA combobox
// over this site's recipes, decision models, harnesses and judgment sets.

import { useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { ArrowRight, Search, Sparkles } from "lucide-react";
import { Logo } from "@/components/Logo";
import { recipeIcon } from "@/components/icons";
import { search } from "@/lib/search";

function EntryIcon({ entry }) {
  if (entry.type === "recipe") {
    const Icon = recipeIcon(entry.icon);
    return <span className="w-6 h-6 rounded-md bg-vsr-blue/10 text-accent-text flex items-center justify-center shrink-0"><Icon size={13} aria-hidden /></span>;
  }
  if (entry.type === "harness") return <span className="w-6 h-6 flex items-center justify-center shrink-0"><Logo id={entry.logo} size={16} /></span>;
  if (entry.type === "model" && entry.providerLogo) {
    // eslint-disable-next-line @next/next/no-img-element
    return <span className="w-6 h-6 flex items-center justify-center shrink-0"><img src={entry.providerLogo} alt="" aria-hidden width={16} height={16} /></span>;
  }
  return <span className="w-6 h-6 rounded-md bg-muted text-muted-foreground flex items-center justify-center shrink-0"><Sparkles size={13} aria-hidden /></span>;
}

export function SearchBox({ index, suggestions }) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const inputRef = useRef(null);
  const router = useRouter();

  const results = useMemo(() => {
    if (query.trim()) return search(index, query);
    return suggestions.map((id) => index.find((e) => e.id === id)).filter(Boolean);
  }, [index, suggestions, query]);

  useEffect(() => {
    const onKey = (e) => {
      if ((e.key === "k" && (e.metaKey || e.ctrlKey)) || (e.key === "/" && document.activeElement === document.body)) {
        e.preventDefault();
        inputRef.current?.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, []);

  const go = (entry) => {
    setOpen(false);
    setQuery("");
    inputRef.current?.blur();
    router.push(entry.href);
  };

  const onKeyDown = (e) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setOpen(true);
      setActive((i) => Math.min(i + 1, results.length - 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((i) => Math.max(i - 1, 0));
    } else if (e.key === "Enter" && open && results[active]) {
      e.preventDefault();
      go(results[active]);
    } else if (e.key === "Escape") {
      setOpen(false);
      inputRef.current?.blur();
    }
  };

  const shown = open && results.length > 0;
  return (
    <div className="relative w-full max-w-md">
      <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-muted-foreground pointer-events-none" aria-hidden />
      <input
        ref={inputRef}
        type="text"
        role="combobox"
        aria-label="Search recipes, models and harnesses"
        aria-expanded={shown}
        aria-controls="site-search-results"
        aria-autocomplete="list"
        aria-activedescendant={shown ? `site-search-${active}` : undefined}
        value={query}
        onChange={(e) => { setQuery(e.target.value); setActive(0); setOpen(true); }}
        onFocus={() => setOpen(true)}
        onBlur={() => setTimeout(() => setOpen(false), 150)}
        onKeyDown={onKeyDown}
        placeholder="Search"
        className="peer w-full rounded-lg border border-border bg-muted/50 hover:bg-muted focus:bg-background pl-9 pr-3 sm:pr-12 py-1.5 text-base sm:text-[13px] placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-vsr-blue/40 transition-colors"
      />
      {!query && (
        <span className="hidden sm:flex absolute inset-y-0 right-2.5 items-center gap-1 pointer-events-none" aria-hidden>
          <kbd className="font-sans text-[11px] text-muted-foreground rounded border border-border bg-background px-1.5 py-px">⌘K</kbd>
        </span>
      )}
      {shown && (
        <ul
          id="site-search-results"
          role="listbox"
          aria-label={query.trim() ? "Search results" : "Suggestions"}
          className="fixed inset-x-3 top-[3.75rem] sm:absolute sm:inset-x-0 sm:top-full sm:mt-1.5 max-h-[70vh] overflow-y-auto rounded-xl border border-border bg-card shadow-xl z-50 py-1"
        >
          {!query.trim() && <li role="presentation" className="px-3 pt-1.5 pb-1 text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">Start here</li>}
          {results.map((entry, i) => (
            <li
              key={`${entry.type}-${entry.id}`}
              id={`site-search-${i}`}
              role="option"
              aria-selected={i === active}
              onMouseDown={(e) => { e.preventDefault(); go(entry); }}
              onMouseEnter={() => setActive(i)}
              className={`mx-1 px-2.5 py-2 rounded-lg flex items-center gap-3 ${i === active ? "bg-muted" : ""}`}
            >
              <EntryIcon entry={entry} />
              <span className="min-w-0 flex-1">
                <span className={`block truncate text-[13px] font-medium ${entry.type === "model" ? "font-mono" : ""}`}>{entry.title}</span>
                <span className="block truncate text-[11px] text-muted-foreground">{entry.detail}</span>
              </span>
              <ArrowRight size={13} className="text-muted-foreground shrink-0" aria-hidden />
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
