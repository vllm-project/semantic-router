// The harness support contract's marks: a harness's level and one check's status, each
// readable without its color.
import { CircleCheck, CircleDashed, FlaskConical, Minus, ShieldCheck } from "lucide-react";
import { LEVELS } from "@/lib/support";

export const PROTOCOLS = { chat: "Chat Completions", responses: "OpenAI Responses", messages: "Anthropic Messages" };

export function LevelBadge({ level, className = "" }) {
  if (!LEVELS[level]) return null;
  const style = level === "supported"
    ? "border-verified/40 text-verified"
    : "border-amber-700/40 text-amber-700 dark:border-amber-400/40 dark:text-amber-400";
  const Icon = level === "supported" ? ShieldCheck : FlaskConical;
  return (
    <span className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[11px] font-medium whitespace-nowrap ${style} ${className}`}>
      <Icon size={12} aria-hidden />
      {LEVELS[level].title}
    </span>
  );
}

const MARKS = {
  done: { Icon: CircleCheck, label: "Done", style: "text-verified" },
  open: { Icon: CircleDashed, label: "Open", style: "text-amber-700 dark:text-amber-400" },
  "not-applicable": { Icon: Minus, label: "Not applicable", style: "text-muted-foreground" },
};

export function StatusMark({ status, showLabel = false }) {
  const { Icon, label, style } = MARKS[status];
  return (
    <span className={`inline-flex items-center gap-1 ${style}`}>
      <Icon size={15} aria-hidden className="shrink-0" />
      <span className={showLabel ? "text-[12px] font-medium whitespace-nowrap" : "sr-only"}>{label}</span>
    </span>
  );
}
