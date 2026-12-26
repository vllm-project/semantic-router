"""`vllm-sr serve`'s Try it example must name a model the listener it calls accepts.

The listener serves chat_completions with an allow-list (`apis.chat_completions.models`).
The Router rejects any other request model on that listener with HTTP 403
model_not_allowed (cli/models.py, ListenerAPI.models). The example below is the
command the CLI prints after a successful `vllm-sr serve`; it must therefore name
a model from that allow-list, not the entrypoint model the listener refuses.
"""

import io
from contextlib import redirect_stdout

import pytest
from cli.runtime_lifecycle import _print_curl_example
from cli.runtime_stack import resolve_runtime_stack


@pytest.mark.parametrize(
    ("entrypoints", "allowed", "expected"),
    [
        ([], ["test-model"], "test-model"),
        ([], ["test-model", "vllm-sr/auto"], "vllm-sr/auto"),
        ([{"model_names": ["preferred"]}], ["other", "preferred"], "preferred"),
        ([{"model_names": ["preferred"]}], ["other"], "other"),
        ([{"model_names": ["preferred"]}], [], "preferred"),
        ([], [], "vllm-sr/auto"),
    ],
)
def test_try_it_example_names_a_model_the_chat_listener_accepts(
    entrypoints, allowed, expected
):
    listeners = [
        {
            "name": "http-8899",
            "address": "0.0.0.0",
            "port": 8899,
            "apis": {"chat_completions": {"models": allowed}},
        }
    ]
    # Preserve the original entrypoint preference when the listener accepts it.
    config = {
        "listeners": listeners,
        "entrypoints": entrypoints,
        "providers": {"defaults": {"model": "test-model"}},
        "recipes": [{"name": "default", "decisions": [{"name": "default-route"}]}],
    }

    output = io.StringIO()
    with redirect_stdout(output):
        _print_curl_example(listeners, resolve_runtime_stack(port_offset=0), config)

    printed = output.getvalue()
    assert f'"model": "{expected}"' in printed, printed
