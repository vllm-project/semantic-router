"use client";
// Pill, ConfigRow, Chip and CopyButton follow the look of vllm-project/recipes'
// CommandBuilder.jsx and BrowseList.jsx (Apache-2.0); rewritten for this site.

import { useCallback, useState } from "react";
import { Check, Copy } from "lucide-react";
import { highlightShell } from "@/lib/shell-highlight";

export function ShellCode({ children }) {
  const text = Array.isArray(children) ? children.join("") : String(children ?? "");
  return highlightShell(text).map((seg, i) =>
    seg.kind === "plain" ? seg.text : <span key={i} className={`sh-${seg.kind}`}>{seg.text}</span>
  );
}

export function CopyButton({ text, label = "Copy", className = "" }) {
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
  return (
    <button
      type="button"
      onClick={copy}
      aria-label={copied ? "Copied" : label}
      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${copied
        ? "bg-green-500/15 text-green-700 dark:text-green-400"
        : "bg-foreground/10 text-foreground/70 hover:bg-foreground/15 hover:text-foreground"} ${className}`}
    >
      {copied ? <Check size={12} aria-hidden /> : <Copy size={12} aria-hidden />}
      <span aria-live="polite">{copied ? "Copied" : label}</span>
    </button>
  );
}

export function Tabs({ label, tabs, active, onChange, className = "" }) {
  return (
    <div role="tablist" aria-label={label} className={`flex gap-0.5 bg-foreground/5 rounded-md p-0.5 w-fit ${className}`}>
      {tabs.map((t) => (
        <button
          key={t.id}
          type="button"
          role="tab"
          aria-selected={t.id === active}
          onClick={() => onChange(t.id)}
          className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${t.id === active ? "bg-background text-foreground shadow-sm dark:bg-foreground/15" : "text-muted-foreground hover:text-foreground"}`}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

export function CommandCard({ code, header, tabs, active, onTab, note, language = "shell", label }) {
  return (
    <div className="rounded-2xl overflow-hidden bg-[var(--command-bg)] text-[var(--command-fg)] border border-border">
      <div className="flex flex-wrap items-center gap-2 px-4 pt-3">
        {header}
        {tabs && tabs.length > 1 && <Tabs label={label || "Variant"} tabs={tabs} active={active} onChange={onTab} />}
        <CopyButton text={code} className="ml-auto" />
      </div>
      {note && <p className="px-4 pt-2 text-[12px] text-[var(--command-fg)]/75 leading-snug">{note}</p>}
      {/* Focusable, so a keyboard can scroll a long line into view. */}
      <pre tabIndex={0} className="px-4 py-3 text-[13px] font-mono leading-relaxed whitespace-pre overflow-x-auto">
        <code>{language === "shell" ? <ShellCode>{code}</ShellCode> : code}</code>
      </pre>
    </div>
  );
}

export function ConfigRow({ label, hint, id, children }) {
  return (
    <div role="group" aria-labelledby={id} className="px-4 py-3 flex flex-col sm:flex-row sm:items-start gap-2 sm:gap-4">
      <div id={id} className="text-[11px] font-semibold text-muted-foreground uppercase tracking-widest sm:w-32 sm:pt-1.5 shrink-0">
        {label}
      </div>
      <div className="flex-1 min-w-0">
        {children}
        {hint && <p className="text-[12px] text-muted-foreground mt-2 leading-snug">{hint}</p>}
      </div>
    </div>
  );
}

// A row of mutually exclusive choices, reachable with the arrow keys like a radio group.
export function PillGroup({ label, value, options, onChange, renderOption }) {
  const onKeyDown = (e) => {
    if (!["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"].includes(e.key)) return;
    const enabled = options.filter((o) => !o.disabled);
    const i = enabled.findIndex((o) => o.id === value);
    const step = e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1;
    const next = enabled[(i + step + enabled.length) % enabled.length];
    if (!next) return;
    e.preventDefault();
    onChange(next.id);
    e.currentTarget.querySelector(`[data-id="${CSS.escape(next.id)}"]`)?.focus();
  };
  return (
    <div role="radiogroup" aria-label={label} className="flex flex-wrap gap-1.5" onKeyDown={onKeyDown}>
      {options.map((o) => (
        <Pill
          key={o.id}
          id={o.id}
          active={o.id === value}
          disabled={o.disabled}
          title={o.title}
          onClick={() => !o.disabled && onChange(o.id)}
        >
          {renderOption ? renderOption(o) : o.label}
        </Pill>
      ))}
    </div>
  );
}

export function Pill({ id, active, disabled, title, onClick, children }) {
  const style = disabled
    ? "border-dashed border-border text-muted-foreground/50 cursor-not-allowed bg-muted/30"
    : active
      ? "border-vsr-blue bg-vsr-blue/5 text-foreground ring-1 ring-vsr-blue/25 shadow-sm"
      : "border-border text-muted-foreground hover:text-foreground hover:border-muted-foreground/40 hover:bg-muted/40";
  return (
    <button
      type="button"
      role="radio"
      data-id={id}
      aria-checked={!!active}
      aria-disabled={disabled || undefined}
      tabIndex={active ? 0 : -1}
      title={title}
      onClick={onClick}
      className={`inline-flex items-center rounded-lg border px-2.5 py-1.5 text-xs transition-all ${style}`}
    >
      {children}
    </button>
  );
}

export function StatusDot({ status, className = "" }) {
  if (status !== "verified") return null;
  return <span className={`inline-block w-1.5 h-1.5 rounded-full bg-verified shrink-0 ${className}`} aria-hidden />;
}

export function Badge({ children, className = "" }) {
  return (
    <span className={`inline-flex items-center gap-1 rounded-md border border-border px-1.5 py-0.5 text-[11px] text-muted-foreground ${className}`}>
      {children}
    </span>
  );
}

// A filter chip on the home page: toggles one value of a facet, with the count that the
// other active filters leave.
export function Chip({ active, count, onClick, children }) {
  const disabled = !active && !count;
  const style = disabled
    ? "border-dashed border-foreground/15 text-muted-foreground/50 cursor-not-allowed"
    : active
      ? "border-vsr-blue bg-vsr-blue/10 text-foreground ring-1 ring-vsr-blue/30 shadow-sm"
      : "border-foreground/20 text-foreground/80 hover:text-foreground hover:border-foreground/40 hover:bg-muted/40";
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-pressed={!!active}
      className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[13px] transition-all ${style}`}
    >
      <span className="font-medium">{children}</span>
      {count != null && <span className={`tabular-nums text-[11px] ${active ? "text-foreground/60" : "text-muted-foreground"}`}>{count}</span>}
    </button>
  );
}
