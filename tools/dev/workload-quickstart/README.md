# Eval for Routing local quickstart

Use this host preview to try the Dashboard workflow with sample calls. It
builds the Dashboard, installs the local SDK and starts a private Postgres
cluster plus two simulated router configs. The demo endpoints and Dashboard
bind to loopback. Postgres listens on a private Unix socket.

## Start

From the Semantic Router checkout on macOS or Linux, have Python 3.10 or later,
uv, the repository's Go and Node toolchains, and PostgreSQL server tools on
PATH. Run:

```sh
python3 tools/dev/workload-quickstart/run.py start
```

Open the printed Dashboard link and use the credentials in the printed
`login.txt`. Leave this terminal running. The default state directory is
`.agent-harness/workload-quickstart`; stop with Ctrl+C. Starting again with the
same state restores the database, projects, and reports. Use `--state PATH` to
start with a separate workspace.

## Capture and compare

1. In **Evaluation → My workload**, create a project. Copy its environment
   variables from **Configure capture** into a second terminal.
2. Send three sample calls through the installed SDK:

   ```sh
   python3 tools/dev/workload-quickstart/run.py sample
   ```

   If you set custom state or ports, use the same options with both commands.
   For your own Python app, see the [SDK install and setup](../../../src/vllm-sr/sdk/README.md).
3. Click **Select replayable on this page**, name the dataset, and click
   **Save dataset**. For an exact-match report, set the expected answer to
   `4` for each of the three selected cases before saving.
4. Under **Compare fixed model and router**, choose the dataset,
   `quickstart-fixed`, and `quickstart-router`. Use **Diagnostics only** for an
   unlabeled dataset or **Exact match against saved answers** for a labeled
   one. Click **Review comparison**, then **Start evaluation**.
5. Open **Run report** to see the paired results and export the summary. Choose
   **Reuse run settings**, select `quickstart-router-v2`, and run again.
   Under **Compare router configs**, select both runs. The revised simulator
   returns a wrong answer at a lower simulated cost. The three-case dataset
   is exploratory, so the report marks adoption evidence as insufficient.

## Manage the workspace

New projects keep inbox traces for 30 days by default. Change that in **Project
settings**. Retention removes inbox entries by arrival date and preserves
saved datasets and runs. Projects created before retention was added keep
their traces until a period is configured. Rotate a project's SDK token when
needed and copy the replacement into any connected application. Project
deletion removes its data and reports after active comparisons finish.

If the Dashboard or capture port is in use, select a different port using
`--dashboard-port`, `--capture-port`, or `--provider-port`. Startup and service
logs live in the state directory. If sample calls stay out of the inbox, check
the selected project and confirm that its current token and endpoint are set
in the sample terminal.

## Verify with a real local router and Ollama model

1. Start Ollama on the host and make sure an OpenAI-compatible chat model is
   available locally. The example uses `qwen3:8b`. Configure an existing
   canonical router recipe to route a test entrypoint to that same model.
2. [Configure a dedicated workload Postgres database and role](../../../website/docs/benchmarking/sr-bench/tasks-and-targets.md#enable-local-workload-project-storage)
   and export `SR_WORKLOAD_DATABASE_URL` for sr-bench. Start the router and
   Dashboard with the supported local-image flow:

   ```bash
   vllm-sr serve --gateway standalone --minimal --dashboard --config ./config.yaml
   ```

   The router must be able to reach Ollama from its container. Use your
   container runtime's host address in backend configuration. For Docker
   Desktop this is `host.docker.internal`. Use the recipe entrypoint model
   name for the routed target. Configure the [Router debug header policy](../../../website/docs/api/headers.md#who-may-turn-on-the-trace)
   to permit receipt collection by sr-bench. For an isolated loopback-only
   development listener, `global.router.headers.debug: any` allows the local
   smoke run to verify the routed config hash.
3. [Register two targets](../../../website/docs/benchmarking/sr-bench/tasks-and-targets.md#register-targets)
   in the sr-bench store used by this stack. Register a `single` target pointed
   at Ollama's OpenAI endpoint and a `mom` target pointed at the running
   router. Supply the active router config hash for the `mom` target. Both
   addresses must be reachable by the sr-bench worker. From the same directory
   and environment used for `vllm-sr serve`, register and verify both targets
   against the managed worker (the linked page's `./data/sr-bench` example is
   for a separate standalone store):

   ```bash
   worker_store="${VLLM_SR_STATE_ROOT_DIR:-$PWD}/.sr-bench/vllm-sr/store"
   vllm-sr benchmark --store "$worker_store" --no-autostart target register --file targets.json
   vllm-sr benchmark --store "$worker_store" --no-autostart target list
   ```

   Check that both target IDs appear in the list before opening the Dashboard.
4. Open **Evaluation → Workload evaluation**, create a project, and copy the
   capture endpoint and token into your application environment. Install the SDK
   and make three completions using the local Ollama endpoint:

   ```bash
   python -m pip install -e './src/vllm-sr/sdk[quickstart]'
   python tools/dev/workload-quickstart/sample.py \
     --base-url http://127.0.0.1:11434/v1 --model qwen3:8b
   ```

5. Select the three replayable captures and save a dataset. Use `4` as the
   reference answer for these sample cases. Review a comparison with the Ollama
   target as the baseline and the Semantic Router target as the candidate.
   Select exact match to verify the reference answers. Leave the spend limit
   blank if neither target has pricing.
6. Start the comparison. Check that both paths complete all three cases and the
   routed arm reports a selected backend and decision. Download the JSON report
   and reopen the run from Dashboard history after refreshing the page.

These three cases verify capture, replay, evidence, and export. Use a
representative held-out dataset and configured pricing to evaluate routing
quality or cost.

## Run the integration tests

With the SDK and workload extra installed, point
`SR_WORKLOAD_TEST_DATABASE_URL` at a disposable Postgres database. Run:

```bash
python -m pytest src/vllm-sr/integration_tests
```
