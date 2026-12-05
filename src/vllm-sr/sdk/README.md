# Eval for Routing Python SDK

Capture OpenAI-compatible Chat Completions in your own application. This local
package is under local development. To try SDK capture through the Dashboard
without configuring a real model, use the [local quickstart](../../../tools/dev/workload-quickstart/README.md).

Open **Dashboard → Evaluation → My workload** and create a project. Copy the
endpoint and ingest token from **Configure capture** into your application
environment. Use the endpoint shown there if your stack uses a port offset.
Then wrap your existing OpenAI client and make a request. The trace inbox
refreshes automatically.

```bash
pip install -e ./src/vllm-sr/sdk
export SR_EVAL_ENDPOINT=http://127.0.0.1:8090
# Set SR_EVAL_TOKEN to the ingest token returned when creating your project.
```

```python
from openai import OpenAI
import sr_eval

sr_eval.init(capture_content=True)  # Explicitly permit replayable prompt/answer capture.
client = sr_eval.wrap_openai(OpenAI())
response = client.chat.completions.create(
    model="your-model",
    messages=[{"role": "user", "content": "What is 2 + 2?"}],
)
print(response.choices[0].message.content)
sr_eval.flush()
print(sr_eval.status())
sr_eval.close()
```

The same wrapper supports `AsyncOpenAI` and `stream=True`. Fully consume or close
streams (prefer a context manager); partial streams are marked non-replayable.
Use `await stream.aclose()` to explicitly close an asynchronous wrapped stream.
Flush/close are synchronous: use `await asyncio.to_thread(sr_eval.flush)` in an
async shutdown hook. The application still sends requests to its original model.
The SDK does not launch evaluations or send a second inference request.

The initial wrapper instruments `client.chat.completions.create`. Responses API,
raw-response helpers, client copies, tool execution and multimodal replay are not
supported yet. Wrap any new client separately. Initialize inside each worker
process after forking; do not share exporter threads across a fork.

Set `sample_rate` to a fraction between 0 and 1 to capture a random sample of
calls. For example, `sr_eval.init(sample_rate=0.1)` captures about 10%.

Content is **off by default**. Metadata-only events cannot be replayed. Pass
`redactor=callable` to sanitize a detached event before export; redaction errors
cause that event to be dropped. Structured credential fields and request headers
are excluded. You must redact sensitive text in prompts and outputs yourself.

Delivery runs in a bounded background queue. `status()` exposes pending, delivered,
dropped and retry counts plus the last error category. Queue overflow, oversized
payloads and exhausted delivery retries drop events without failing model calls.
`flush()` waits for attempts, not guaranteed success: inspect `dropped` afterward.
Unsent events can be lost on process exit/crash. Use the ingest-only project token,
never the dashboard/service administration token.

## Save a workload dataset

In **Evaluation → My workload**, select replayable calls from the trace inbox
or choose a JSONL file under **Upload JSONL**. The file should contain one
`sr-workload-v1` capture event per line. Download the sample from the Dashboard
for the required fields. The upload limit is 500 records and 1 MiB.

**Preview upload** shows which rows can be replayed, which are duplicates and
why other rows were excluded. Review the selection before saving. You can mix
captured and uploaded cases, label an expected answer, and optionally split
related calls into development and holdout groups. A saved dataset is a snapshot.
Save a new version to change the cases or labels.

## Compare a fixed model and router

In **My workload**, scroll to **Compare fixed model and router**. Pick a saved
dataset, registered fixed model, and router target with a config hash. Choose
diagnostics or exact matching against the dataset's saved expected answers.
Review the workload, call limits, and cost estimate before starting. Each case
shows both answers, which backend the router selected, and available usage,
latency, and cost. The runs list can reopen saved results after a reload.

## Evaluate a config change

Open a completed comparison to see the **Run report**. It includes quality
coverage, cost per request, latency percentiles, and links to regressed pairs.
Use SDK tags to group cases. Mark decision-critical tags under **Adoption
criteria** when reviewing a plan.

Choose **Reuse run settings**, then review and start the run with the revised
registered router target. Under **Compare router configs**, select the previous
and current runs. Both runs must use the same dataset version, split, scorer,
fixed model, and limits. Export a run's summary with **Download report JSON**.
