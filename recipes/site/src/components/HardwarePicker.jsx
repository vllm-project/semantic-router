"use client";

import { useMemo } from "react";
import { Cpu, ExternalLink } from "lucide-react";
import { Logo } from "@/components/Logo";
import { PillGroup, StateIcon, StateLegend } from "@/components/ui";
import { STATES, hardwareState } from "@/lib/hardware";
import { brandLogo } from "@/lib/logos";
import { SITE } from "@/lib/site";

const BRAND_ORDER = ["CPU", "AMD", "NVIDIA"];

function BrandLabel({ brand }) {
  const logo = brandLogo(brand);
  return (
    <span className="w-20 shrink-0 inline-flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
      {logo === "amd" ? <Logo id="amd" size={10} label="AMD" className="text-foreground/80" /> : logo ? <><Logo id={logo} size={14} />{brand}</> : <><Cpu size={13} aria-hidden />{brand}</>}
    </span>
  );
}

export function recordUrl(record) {
  return record?.source ? `${SITE.repo}/blob/main/${record.source}` : null;
}

// What backs a verified state: the record that measured it, else the model's recorded reference
// answers (its docs page). The link and its words.
export function evidence(dm, state) {
  if (state.state !== "verified") return null;
  if (state.record) return { href: recordUrl(state.record), text: state.record.source.split("/").pop() };
  return dm?.referencesUrl ? { href: dm.referencesUrl, text: "recorded reference answers" } : null;
}

// The hardware rows for one decision model: each piece of hardware shows whether the model is
// verified there, runs there unverified, or doesn't run there (and why). `lockUnsupported`
// disables what it can't run on (a model's own page); otherwise picking it is the caller's to handle.
export function HardwarePicker({ hardware, dm, value, onChange, lockUnsupported = false }) {
  const brands = useMemo(() => {
    const groups = new Map();
    for (const h of Object.values(hardware)) {
      const key = h.platform === "cpu" ? "CPU" : h.brand;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(h);
    }
    return [...groups].sort((a, b) => BRAND_ORDER.indexOf(a[0]) - BRAND_ORDER.indexOf(b[0]));
  }, [hardware]);
  const selected = hardwareState(dm, hardware[value], hardware);
  const backing = evidence(dm, selected);
  return (
    <div className="space-y-2">
      <div className="space-y-1.5">
        {brands.map(([brand, profiles]) => (
          <div key={brand} className="flex flex-wrap items-center gap-2">
            <BrandLabel brand={brand} />
            <PillGroup
              label={`${brand} hardware`}
              value={value}
              onChange={onChange}
              options={profiles.map((h) => {
                const s = hardwareState(dm, h, hardware);
                return {
                  id: h.id, h, s,
                  disabled: lockUnsupported && s.state === "unsupported",
                  muted: s.state === "unsupported",
                  title: [h.description || h.displayName, `${dm?.title}: ${STATES[s.state].label}`, s.reason].filter(Boolean).join(". "),
                };
              })}
              renderOption={(o) => (
                <>
                  <StateIcon state={o.s.state} className="mr-1.5" />
                  <span className="font-semibold">{o.h.displayName}</span>
                  {o.h.perGpuGb > 0 && <span className="text-muted-foreground ml-1.5 font-mono">{o.h.perGpuGb}G/GPU</span>}
                  <span className="sr-only">, {STATES[o.s.state].label}</span>
                </>
              )}
            />
          </div>
        ))}
      </div>
      <StateLegend className="pt-1" />
      <p className="text-[12px] leading-snug flex flex-wrap items-center gap-x-1.5" aria-live="polite">
        <StateIcon state={selected.state} />
        <span className={selected.state === "verified" ? "text-verified font-medium" : "text-foreground/85 font-medium"}>
          {dm?.title}: {STATES[selected.state].label}{selected.state === "verified" ? ` on ${hardware[value]?.displayName}` : ""}
        </span>
        {selected.reason && <span className="text-muted-foreground">· {selected.reason}</span>}
        {backing && (
          <a href={backing.href} className="inline-flex items-center gap-1 text-accent-text hover:underline">
            · {backing.text} <ExternalLink size={10} aria-hidden />
          </a>
        )}
      </p>
    </div>
  );
}
