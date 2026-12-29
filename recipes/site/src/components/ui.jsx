"use client";
// The site's shared parts. The copy button follows vllm-project/recipes' CommandBuilder.jsx (Apache-2.0).

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { Ban, Check, ChevronDown, CircleCheck, CircleDashed, Copy, Plus } from "lucide-react";
import { highlightShell } from "@/lib/shell-highlight";

export function ShellCode({ children }) {
  const text = Array.isArray(children) ? children.join("") : String(children ?? "");
  return highlightShell(text).map((seg, i) =>
    seg.kind === "plain" ? seg.text : <span key={i} className={`sh-${seg.kind}`}>{seg.text}</span>
  );
}

export function CopyButton({ text, label = "Copy", icon = Copy, iconOnly = false, className = "" }) {
  const [copied, setCopied] = useState(false);
  const copy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      return;
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }, [text]);
  const Icon = copied ? Check : icon;
  return (
    <button
      type="button"
      onClick={copy}
      aria-label={copied ? "Copied" : label}
      className={`inline-flex shrink-0 items-center justify-center gap-2 rounded-md text-[13px] transition-colors ${iconOnly ? "size-9" : "h-9 px-3"} ${copied ? "text-[var(--sh-string)]" : "text-[var(--command-dim)] hover:bg-white/10 hover:text-white"} ${className}`}
    >
      <Icon size={16} aria-hidden />
      <span aria-live="polite" className={iconOnly ? "sr-only" : ""}>{copied ? "Copied" : iconOnly ? "" : label}</span>
    </button>
  );
}

// The neighbours of a page, in one line under the header: the other recipes, the models of a family, the agents.
export function PageNav({ label, items }) {
  return (
    <div className="border-b border-border">
      <nav aria-label={label} className="wrap -mb-px flex gap-7 overflow-x-auto pt-8 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
        {items.map((i) => (
          <Link key={i.href} prefetch={false} href={i.href} aria-current={i.current ? "page" : undefined}
            className={`shrink-0 whitespace-nowrap border-b-2 pb-3.5 text-[15px] transition-colors ${i.current ? "border-accent text-foreground" : "border-transparent text-muted-foreground hover:text-foreground"}`}>
            {i.title}
          </Link>
        ))}
      </nav>
    </div>
  );
}

// A section's title.
export const TITLE = "text-[2.125rem] font-semibold leading-[1.08] tracking-[-0.034em] sm:text-title";

export function Field({ label, children }) {
  return (
    <div>
      <p className="mb-2.5 text-small text-muted-foreground" aria-hidden>{label}</p>
      {children}
    </div>
  );
}

// Where a page's commands are, on a dark ground in both themes: the choices beside one block.
export function RunSection({ title, side, className = "", children }) {
  return (
    <section id="run" aria-labelledby="run-title" className={`dark scroll-mt-16 bg-background py-20 text-foreground lg:py-28 ${className}`}>
      <div className="wrap grid items-start gap-x-16 gap-y-12 lg:grid-cols-[22rem_minmax(0,1fr)]">
        <div className="space-y-8 lg:sticky lg:top-28">
          <h2 id="run-title" className={TITLE}>{title}</h2>
          {side}
        </div>
        <div className="min-w-0">{children}</div>
      </div>
    </section>
  );
}

// Where to run it, and the steps in order. Only what can be copied has a box.
export function RunSteps({ target, onTarget, aside, children }) {
  return (
    <>
      {onTarget && (
        <div className="mb-12 flex flex-wrap items-center justify-between gap-4 lg:mb-14">
          <Segmented label="Deployment target" options={[{ id: "docker", label: "Docker" }, { id: "kubernetes", label: "Kubernetes" }]} value={target} onChange={onTarget} />
          {aside}
        </div>
      )}
      <ol className="space-y-12 lg:space-y-14">{children}</ol>
    </>
  );
}

export function StepItem({ n, title, summary, aside, children }) {
  return (
    <li>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="flex items-baseline gap-4 text-head font-semibold">
          <span className="font-mono text-[15px] text-muted-foreground" aria-hidden>{n}</span>
          <span><span className="sr-only">Step {n}: </span>{title}</span>
        </h3>
        {aside}
      </div>
      {summary && <p className="mt-2 max-w-[42rem] text-pretty text-muted-foreground">{summary}</p>}
      {children}
    </li>
  );
}

// One command, or a request (dense); a long line wraps.
export function Command({ code, language = "shell", label, dense = false }) {
  return (
    <div className="mt-5 flex items-start gap-2 rounded-xl bg-[var(--command-bg)] py-3.5 pl-5 pr-2.5 text-[var(--command-fg)] sm:pl-6 sm:pr-3.5">
      <pre className={`min-w-0 flex-1 whitespace-pre-wrap py-1.5 font-mono [overflow-wrap:anywhere] ${dense ? "text-[13.5px] leading-[1.75]" : "text-[15px] leading-[1.7]"}`}><code>{language === "shell" ? <ShellCode>{code}</ShellCode> : code}</code></pre>
      <CopyButton text={code} label={label} iconOnly />
    </div>
  );
}

// A part of a page that opens on its title, or on a link to it (/r/<recipe>/#changelog).
export function Disclosure({ id, title, children }) {
  const ref = useRef(null);
  useEffect(() => {
    const reveal = () => {
      if (id && window.location.hash === `#${id}`) ref.current.open = true;
    };
    reveal();
    window.addEventListener("hashchange", reveal);
    return () => window.removeEventListener("hashchange", reveal);
  }, [id]);
  return (
    <details ref={ref} id={id} className="group scroll-mt-20 border-b border-border first:border-t">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-6 py-6 text-head font-semibold transition-colors hover:text-accent-text [&::-webkit-details-marker]:hidden">
        {title}
        <Plus size={20} className="shrink-0 text-muted-foreground transition-transform duration-200 group-open:rotate-45" aria-hidden />
      </summary>
      <div className="pb-12 pt-2">{children}</div>
    </details>
  );
}

// One choice of a few, side by side; the arrow keys move it.
export function Segmented({ label, options, value, onChange, small = false, className = "" }) {
  const onKeyDown = (e) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const next = options[(options.findIndex((o) => o.id === value) + step + options.length) % options.length];
    onChange(next.id);
    e.currentTarget.querySelector(`[data-id="${CSS.escape(next.id)}"]`)?.focus();
  };
  return (
    <div role="radiogroup" aria-label={label} onKeyDown={onKeyDown} className={`inline-flex max-w-full rounded-lg bg-muted p-1 ${className}`}>
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          role="radio"
          data-id={o.id}
          aria-checked={o.id === value}
          tabIndex={o.id === value ? 0 : -1}
          onClick={() => onChange(o.id)}
          className={`inline-flex items-center gap-2 whitespace-nowrap rounded-[7px] leading-none transition-colors ${small ? "px-3 py-1.5 text-[13px]" : "px-3.5 py-2 text-small"} ${o.id === value ? "bg-background text-foreground shadow-sm dark:bg-border-strong" : "text-muted-foreground hover:text-foreground"}`}
        >
          {o.icon}{o.label}
        </button>
      ))}
    </div>
  );
}

// A native select in the site's look: the system's own list, on a phone too. groups: [{ label, options }].
export function Select({ label, value, onChange, options = [], groups = [], active = false, compact = false, className = "" }) {
  const option = (o) => <option key={o.id} value={o.id} disabled={o.disabled}>{o.label}</option>;
  return (
    <span className={`relative inline-flex min-w-0 ${className}`}>
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className={`w-full cursor-pointer appearance-none truncate rounded-lg border bg-background transition-colors hover:border-foreground/40 [&>optgroup]:bg-background [&>option]:bg-background ${compact ? "h-9 pl-3 pr-8 text-[13px]" : "h-11 pl-3.5 pr-9 text-[15px]"} ${active ? "border-accent text-foreground" : "border-border-strong"}`}
      >
        {options.map(option)}
        {groups.map((g) => <optgroup key={g.label} label={g.label}>{g.options.map(option)}</optgroup>)}
      </select>
      <ChevronDown size={16} className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-muted-foreground" aria-hidden />
    </span>
  );
}

// A hardware state's mark: a green check, a dashed circle, or a ban sign.
export function StateIcon({ state, size = 13, className = "" }) {
  if (state === "verified") return <CircleCheck size={size} className={`text-verified shrink-0 ${className}`} aria-hidden />;
  if (state === "unsupported") return <Ban size={size} className={`text-muted-foreground/70 shrink-0 ${className}`} aria-hidden />;
  return <CircleDashed size={size} className={`text-muted-foreground shrink-0 ${className}`} aria-hidden />;
}

// The mark of a new model, wherever it stands: one solid blue, bright on a dark ground.
export function NewMark({ size = "md", onDark = false }) {
  const box = { sm: "px-1 py-[3px] text-[10px]", md: "px-1.5 py-1 text-[11px]", lg: "px-2 py-1 text-[13px]" }[size];
  return (
    <span className={`inline-flex shrink-0 items-center rounded-md font-sans font-semibold leading-none tracking-normal ${box} ${onDark ? "bg-vsr-blue text-[#02042a]" : "bg-accent text-on-accent"}`}>
      New
    </span>
  );
}
