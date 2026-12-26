import { thresholdsOf } from "./calibrated.ts";
import type { CalibrationState } from "./calibrated.ts";
import { APPS } from "./settings.ts";
import type { Settings } from "./settings.ts";
import { LINES } from "./view.ts";

// What `vsr_settings` reports. The runtime line names the runtime the client asks, which a `/connect` credential
// can replace, not the one the options name.
export function settingsReport(
  settings: Settings,
  runtime: { url(): string; named(): string },
  state: CalibrationState,
): string {
  const lines = thresholdsOf(settings);
  return [
    `apps: ${APPS.map((app) => `${app} ${settings.apps[app] ? "on" : "off"}`).join(", ")}`,
    `waits: ${(["redact", "shield", "guard"] as const).map((app) => `${app} ${settings.waits[app] === "done" ? "until done" : `${(settings.waits[app] as number) / 1000}s`}`).join(", ")}`,
    `router: goal ${settings.routing.goal}, your turns ${settings.routing.turns ? "routed" : "yours"}, ${settings.routing.tiers.length ? "tiers " + settings.routing.tiers.map((tier) => tier.model).join(", ") : "no tiers in the options"}`,
    "thresholds, each line in the order `thresholds` takes them:",
    ...APPS.flatMap((app) =>
      LINES[app].map(
        ([name, does], index) =>
          `- ${app} ${name.toLowerCase()} ${lines[app][index]!.toFixed(2)}${state.manual.includes(app) ? " (set by the user)" : state.apps.includes(app) ? " (calibrated)" : ""}: ${does}`,
      ),
    ),
    `runtime: ${runtime.url()}${runtime.named() ? ` · model ${runtime.named()}` : ""}`,
  ].join("\n");
}
