# vSR Hermes Agent plugin

- Keep the plugin self-contained. Use the public Hermes SDK and the
  `/v1/decisions` HTTP API. The plugin adds no Python dependencies to Hermes.
- Return a route for each new child. Hermes owns credentials, parent and
  child sessions, tools, concurrency and provider fallback.
- Send only the goal as decision input. Keep prompts, skill names and tool
  content out of the activity view and out of logs.
- Match events using Hermes IDs. A missing observation is unknown. Never
  assign a result using goal text, sibling order or the order of callbacks.
- Run the standard-library suite in [DEVELOPMENT.md](DEVELOPMENT.md).
  For SDK or routing changes also run the opt-in CLI checks there.
