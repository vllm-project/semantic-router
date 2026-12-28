"use client";
// The header search, after vllm-project/recipes' SearchBox.jsx (Apache-2.0): ⌘K or / focuses it,
// the arrow keys move through the results and Enter opens one. Rewritten as an ARIA combobox
// over this site's recipes, decision models and harnesses.

import { useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { ArrowRight, Search } from "lucide-react";
import { Logo } from "@/components/Logo";
import { recipeIcon } from "@/components/icons";
import { NewMark } from "@/components/ui";
import { search } from "@/lib/search";

function EntryIcon({ entry }) {
  if (entry.type === "recipe") {
    const Icon = recipeIcon(entry.icon);
    return <span className="w-6 h-6 rounded-md bg-wash text-accent-text flex items-center justify-center shrink-0"><Icon size={14} aria-hidden /></span>;
  }
  if (entry.type === "harness") return <span className="w-6 h-6 flex items-center justify-center shrink-0"><Logo id={entry.logo} size={16} /></span>;
  // eslint-disable-next-line @next/next/no-img-element
  return <span className="w-6 h-6 flex items-center justify-center shrink-0">{entry.providerLogo && <img src={entry.providerLogo} alt="" aria-hidden width={16} height={16} />}</span>;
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
    <div className="relative w-full min-w-0 max-w-60">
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
        className="h-10 w-full rounded-lg bg-muted pl-9 pr-3 text-base transition-colors placeholder:text-muted-foreground focus:bg-background focus:outline-2 focus:outline-offset-0 focus:outline-accent sm:text-[15px] xl:pr-12"
      />
      {!query && (
        <span className="hidden xl:flex absolute inset-y-0 right-2.5 items-center gap-1 pointer-events-none" aria-hidden>
          <kbd className="font-sans text-[12px] font-medium text-muted-foreground">⌘K</kbd>
        </span>
      )}
      {shown && (
        <ul
          id="site-search-results"
          role="listbox"
          aria-label={query.trim() ? "Search results" : "Suggestions"}
          className="fixed inset-x-3 top-16 z-50 max-h-[70vh] overflow-y-auto rounded-2xl border border-border bg-card p-2 shadow-2xl sm:absolute sm:inset-x-auto sm:right-0 sm:top-full sm:mt-2 sm:w-[26rem]"
        >
          {!query.trim() && <li role="presentation" className="px-3 pb-2 pt-1.5 text-small text-muted-foreground">Start here</li>}
          {results.map((entry, i) => (
            <li
              key={`${entry.type}-${entry.id}`}
              id={`site-search-${i}`}
              role="option"
              aria-selected={i === active}
              onMouseDown={(e) => { e.preventDefault(); go(entry); }}
              onMouseEnter={() => setActive(i)}
              className={`flex cursor-pointer items-center gap-3 rounded-lg px-3 py-2.5 ${i === active ? "bg-muted" : ""}`}
            >
              <EntryIcon entry={entry} />
              <span className="min-w-0 flex-1">
                <span className="flex items-center gap-1.5">
                  <span className={`truncate text-[15px] ${entry.type === "model" ? "font-mono text-[14px]" : ""}`}>{entry.title}</span>
                  {entry.isNew && <NewMark />}
                </span>
                <span className="block truncate text-[13px] text-muted-foreground">{entry.detail}</span>
              </span>
              <ArrowRight size={13} className="text-muted-foreground shrink-0" aria-hidden />
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
