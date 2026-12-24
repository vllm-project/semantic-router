"""`vllm-sr serve`'s Try it example must name a model the listener it calls accepts.

The listener serves chat_completions with an allow-list (`apis.chat_completions.models`).
The Router rejects any other request model on that listener with HTTP 403
model_not_allowed (cli/models.py, ListenerAPI.models). The example below is the
command the CLI prints after a successful `vllm-sr serve`; it must therefore name
a model from that allow-list, not the entrypoint model the listener refuses.
"""

import io
from contextlib import redirect_stdout

from cli.runtime_lifecycle import _print_curl_example
from cli.runtime_stack import resolve_runtime_stack


def test_try_it_example_names_a_model_the_chat_listener_accepts():
    listeners = [
        {
            "name": "http-8899",
            "address": "0.0.0.0",
            "port": 8899,
            "apis": {"chat_completions": {"models": ["test-model"]}},
        }
    ]
    # No authored entrypoints: the Router serves its built-in vllm-sr/auto
    # entrypoint, which this listener's allow-list does not accept.
    config = {
        "listeners": listeners,
        "providers": {"defaults": {"model": "test-model"}},
        "recipes": [{"name": "default", "decisions": [{"name": "default-route"}]}],
    }

    output = io.StringIO()
    with redirect_stdout(output):
        _print_curl_example(listeners, resolve_runtime_stack(port_offset=0), config)

    printed = output.getvalue()
    allowed = listeners[0]["apis"]["chat_completions"]["models"]
    assert '"model":' in printed
    assert any(f'"model": "{model}"' in printed for model in allowed), printed
