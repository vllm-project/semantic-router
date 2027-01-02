// The harness support contract's marks: a harness's level and one check's status, each readable
// without its color.
import { Check, Minus } from "lucide-react";
import { LEVELS } from "@/lib/support";

export const PROTOCOLS = { chat: "Chat Completions", responses: "OpenAI Responses", messages: "Anthropic Messages" };

export function LevelText({ level }) {
  if (!LEVELS[level]) return null;
  return <span className={level === "supported" ? "text-verified" : "text-warn"}>{LEVELS[level].title}</span>;
}

const LABELS = { done: "Done", open: "Open", "not-applicable": "Not applicable" };

// Done is a filled disc with a check, open an empty ring, not applicable a dash.
export function StatusMark({ status, showLabel = false }) {
  return (
    <span className="inline-flex items-center gap-2.5">
      <span aria-hidden className={`inline-flex size-6 shrink-0 items-center justify-center rounded-full ${status === "done" ? "bg-accent text-on-accent" : status === "open" ? "border-2 border-warn" : "text-muted-foreground"}`}>
        {status === "done" && <Check size={14} strokeWidth={3} />}
        {status === "not-applicable" && <Minus size={16} />}
      </span>
      <span className={showLabel ? "whitespace-nowrap text-[15px]" : "sr-only"}>{LABELS[status]}</span>
    </span>
  );
}
