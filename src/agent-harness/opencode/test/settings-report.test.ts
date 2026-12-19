import assert from "node:assert/strict";
import { test } from "node:test";
import { RuntimeClient } from "../src/runtime.ts";
import { parseSettings } from "../src/settings.ts";
import { settingsReport } from "../src/settings-report.ts";

const state = { apps: [], manual: [] };
const runtimeLine = (report: string) =>
  report.split("\n").find((line) => line.startsWith("runtime: "));

test("vsr_settings names the runtime a /connect credential put in place, and the options' one once it is removed", () => {
  const settings = parseSettings({
    runtimeUrl: "http://127.0.0.1:8790/v1/decisions",
    runtimeModel: "options-model",
  });
  const runtime = new RuntimeClient(settings, { token: () => undefined });
  assert.equal(
    runtimeLine(settingsReport(settings, runtime, state)),
    "runtime: http://127.0.0.1:8790/v1/decisions · model options-model",
  );
  assert.equal(
    runtime.connect({
      url: "https://router.example.test/v1/decisions",
      model: "connected-model",
      token: "fixture-token",
    }),
    true,
  );
  assert.equal(
    runtimeLine(settingsReport(settings, runtime, state)),
    "runtime: https://router.example.test/v1/decisions · model connected-model",
  );
  runtime.connect(undefined);
  assert.equal(
    runtimeLine(settingsReport(settings, runtime, state)),
    "runtime: http://127.0.0.1:8790/v1/decisions · model options-model",
  );
});
