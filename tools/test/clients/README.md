# Client matrix

Pinned OpenAI clients reach the Router built from this checkout, or a Router
image, and the Router reaches each backend through its own provider adapter. A
replay server answers those provider calls with the codec's recorded captures,
so a run needs no provider credential, paid traffic or GPU, and every result is
reproducible.

A row is one client, backend and operation:

| Dimension | Values |
| --- | --- |
| Client | `openai-python` (`openai` on PyPI, pinned in `requirements.in`), `openai-node` (`openai` on npm, pinned in `package.json`) |
| Backend | `ollama`, `openrouter` |
| Operation | `buffered-chat`, `streamed-tool-call` |

That makes eight rows. Each client runs in its own process and reads the
Router's answer the way an application does: `chat.completions.create` for
buffered Chat, and `chat.completions.stream` for the tool call, reading every
chunk before it takes the final completion. A row passes when the client is the
pinned version and receives what the capture holds: the answer text and finish
reason, or one tool call with an ID, its name, and arguments that decode to the
captured JSON object.

| Backend | Router provider | Buffered Chat | Streamed tool call |
| --- | --- | --- | --- |
| `ollama` | `ollama`, base path `/v1` | `providers/ollama-0.40.17-chat-text-out.json` | `providers/ollama-0.40.17-chat-tool-call-stream.sse` |
| `openrouter` | `openrouter`, base path `/api/v1` | `contracts/openrouter-chat-response-in.json` | `golden/capability/061-chat-openrouter-reasoning-details-stream-in.json`, case `openrouter_gemini_recorded_tool_turn` |

The captures live in `src/semantic-router/pkg/protocolcodec/testdata/`. The
replay server serves them byte for byte, under each backend's base path, and
refuses a request for another model, or a tool-call request that does not
declare the captured tool.

## The malformed-fragment control

The `openrouter-malformed-tool-arguments` backend replays the OpenRouter
captures with the one tool-argument fragment replaced by `{"city":Paris}`,
which no JSON decoder reads. For each client, its streamed row must fail, with
the pinned client raising the Router's `invalid_stream_tool_arguments` stream
error, while its buffered row still passes. Each of these four control rows is
its own case, and a streamed control that fails any other way does not hold.
The control shows that one broken stream fails only its own row.

## Run

```bash
make test-client-matrix
```

The target builds `bin/router`, installs the pinned Python client in
`.agent-harness/client-matrix` and the pinned JavaScript client with `npm ci`,
then starts the Router in standalone mode on a free local port. The JavaScript
client needs Node 22 or newer; without one on `PATH`, the target installs the
repository's pinned Node. Options:

| Variable | Effect |
| --- | --- |
| `CLIENT_MATRIX_ROUTER` | The Router binary to run; defaults to this checkout's `bin/router` |
| `CLIENT_MATRIX_ROUTER_IMAGE` | Run this Router image instead, and skip the Router build |
| `CLIENT_MATRIX_ROW` | Run only this row, such as `openai-node/openrouter/streamed-tool-call` |
| `CLIENT_MATRIX_REPORT` | Also write the JSON report here, with the Router's log beside it |

A Router image runs in a container on the local Docker, through its own
entrypoint in standalone mode, as a `vllm-sr serve` stack starts it: the config
path as its argument and `VLLM_SR_GATEWAY=standalone`. The container reaches the
replay server on this host as `host.docker.internal`, so for an image run the
replay server listens on every address. The config is copied into the
container, so the Docker daemon needs no access to this host's files. The image
must already be in the local image store:

```bash
docker pull ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0
make test-client-matrix CLIENT_MATRIX_ROUTER_IMAGE=ghcr.io/vllm-project/semantic-router/vllm-sr:v0.5.0 \
  CLIENT_MATRIX_ROW='openai-node/openrouter/streamed-tool-call'
```

## Report

`rows` holds the eight rows and `controls` the four control rows, each with the
result it must have, and `expected_error` on a streamed control. Every row
records what was tested:

| Field | Meaning |
| --- | --- |
| `router_sha256` | SHA-256 of the Router binary the clients reached, inside the image for an image run |
| `client`, `client_package`, `client_version`, `client_runtime` | The client and the version and runtime that actually ran |
| `backend`, `backend_provider` | The backend and the Router provider adapter that served it |
| `operation` | `buffered-chat` or `streamed-tool-call` |
| `obtained` | `replayed`: the provider's side came from a capture |
| `capture` | The replayed capture |
| `result`, `problems` | `passed` or `failed`, and why |
| `held` | Whether the row had the result it must have; a case fails exactly when its row does not hold |

The report's `router` names the binary, or for an image run the image, its
image ID, repository digests and platform.

## CI

The **Client Matrix** component contract runs `make test-client-matrix` on pull
requests that change this directory or the Router paths a client's answer goes
through: `llmprotocol`, `protocolcodec`, `gateway`, `upstream` and the native
gateway. Its receipt lists each row and control as its own case, beside the
release check's unit tests, and the JSON report and the Router log are in the
job's component evidence.

## Release check

A release candidate is checked as people install it: the staged `vllm-sr`
wheel and the Router image it starts. The Release workflow's **Check Clients
Against the Staged Release** job runs after the wheel and the images are built
and before any publisher, which waits for it:

```bash
make test-client-matrix-release CLIENT_MATRIX_WHEEL=<staged wheel> \
  CLIENT_MATRIX_ROUTER_IMAGE=<the staged Router image, as loaded> CLIENT_MATRIX_RELEASE_TAG=<tag>
```

`release_matrix.py` installs the wheel on its own and asks it which Router image
it starts, `ghcr.io/vllm-project/semantic-router/vllm-sr:<tag>` for a release.
A wheel that starts any other image fails the check without running a row.
The matrix then runs that image, and again the image the last stable release's
wheel starts: the highest stable `vllm-sr` on PyPI below the candidate, unless
`CLIENT_MATRIX_BASELINE` names a version or `none`. Both runs use the same
pinned clients on the same captures, so a row compares only with the same row
run by the same client version. The comparison marks each row and control
`unchanged`, `regressed`, `fixed` or `not_compared`, with a reason when the
baseline did not run it, either run recorded no client version, as when the
client could not start, or the baseline ran another client version.

`CLIENT_MATRIX_RELEASE_DIR` receives both reports with their Router and pytest
logs, `client-matrix-release.json` and `client-matrix-release.md`. The job
writes the Markdown into its summary, and the GitHub Release attaches both
files. The check judges every row and control the matrix defines, not only
the ones a run recorded: a candidate row or control that did not hold, or that
the run recorded no result for, fails the check, and so does a run whose pytest
verdict the report does not explain. A baseline that cannot run, such as one
whose image cannot be pulled, is reported as not compared and never fails the
candidate.

Live canaries stay out of this check. Every row is replayed and no row reaches
a live backend; the comparison reports the live canaries as not run, which is
not a pass, and repeats each backend's catalog verification date unchanged,
because a replayed pass cannot renew it.

### Reproduce a release candidate row

A broken row's summary names the row and the command to rerun it. The staged
Router image is the run's `ci-image-vllm-sr` artifact, kept for three days: an
OCI archive with an image per platform. Load yours under the name the wheel
starts:

```bash
gh run download <run ID> --repo vllm-project/semantic-router --name ci-image-vllm-sr --dir vllm-sr-image
skopeo copy --override-os linux --override-arch arm64 oci-archive:vllm-sr-image/image.tar \
  docker-daemon:ghcr.io/vllm-project/semantic-router/vllm-sr:<tag>
make test-client-matrix CLIENT_MATRIX_ROUTER_IMAGE=ghcr.io/vllm-project/semantic-router/vllm-sr:<tag> \
  CLIENT_MATRIX_ROW='<row>'
```

Use `--override-arch amd64` on an x86-64 host. Once the release is published,
`docker pull` of the same name replaces the first two commands.

## Change a pin or add a client

To move a pin, change `requirements.in` and run
`uv pip compile tools/test/clients/requirements.in -o tools/test/clients/requirements.txt --python-version 3.12`
from the repository root, or change `package.json` and run
`npm install --package-lock-only` here. A client is a program that reads one
case as JSON on stdin and writes what it received on stdout, as
`openai_python.py` and `openai_node.mjs` do; add it to `CLIENTS` in
`client_matrix.py`.
