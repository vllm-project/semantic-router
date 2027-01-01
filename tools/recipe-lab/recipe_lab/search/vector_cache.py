"""Content-addressed, development-only native replay intermediates."""

import json
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path

from recipe_lab.core import durable, workset
from recipe_lab.core.loop_evidence import check, digest, sha
from recipe_lab.run.decision_cache import decision_socket


def ordered(value):
    return digest(json.dumps(value, separators=(",", ":"), allow_nan=False).encode())


class VectorCache:
    """One entry per entire ordered trajectory and candidate, never per turn."""

    def __init__(
        self, folder, runtime, configs, rows, manifest, helper, public, strong
    ):
        self.root = Path(folder)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        parent = next(iter(configs))
        self.packet = ordered(
            [
                "recipe-lab-native-v2",
                sha(runtime),
                digest(Path(helper).read_bytes()),
                public,
                strong,
                parent,
                configs[parent],
                rows,
                manifest,
            ]
        )

    def path(self, key, doc):
        return self.root / (ordered([self.packet, key, doc]) + ".json")

    def load(self, path):
        with workset.phase("lookup"):
            try:
                entry = json.loads(path.read_bytes())
                if entry["checksum"] == ordered(
                    [
                        path.stem,
                        entry["models"],
                        entry["policies"],
                        entry["transitions"],
                    ]
                ):
                    workset.count("vector_hits")
                    return entry["models"], entry["policies"], entry["transitions"]
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                pass
        workset.count("vector_misses")
        return None

    def save(self, path, models, policies, transitions):
        with workset.phase("store"):
            item = {
                "models": models,
                "policies": policies,
                "transitions": transitions,
                "checksum": ordered([path.stem, models, policies, transitions]),
            }
            durable.publish(path, json.dumps(item).encode(), replace=True)


def options(parser):
    parser.add_argument(
        "--replay-cache", help="private directory for exact native route vectors"
    )
    parser.add_argument(
        "--runtime-sha256", help="pin the immutable deployment and model artifacts"
    )
    parser.add_argument(
        "--decision-socket",
        help="share deterministic decisions from this frozen local runtime during replay",
    )


@contextmanager
def session(args):
    folder = getattr(args, "replay_cache", None)
    runtime = getattr(args, "runtime_sha256", None)
    check(
        bool(folder) == bool(runtime), "supply both --replay-cache and --runtime-sha256"
    )
    upstream = getattr(args, "decision_socket", None)
    socket = decision_socket(upstream) if upstream else nullcontext((None, {}))
    with socket as (path, counters):
        pair = (f"unix://{upstream}", f"unix://{path}") if upstream else None
        with workset.scope(
            cache_dir=folder,
            runtime=sha(runtime) if runtime else None,
            socket_pair=pair,
        ):
            try:
                yield
            finally:
                for name, value in counters.items():
                    workset.count("semantic_" + name, value)


def redirect(doc):
    pair = workset.option("socket_pair")
    if not pair:
        return doc
    result = deepcopy(doc)
    targets = result.get("global", {}).get("model_catalog", {}).get("deployments", {})
    matches = [
        d
        for d in targets.values()
        if d.get("provider") == "model_runtime" and d.get("endpoint") == pair[0]
    ]
    check(matches, "decision socket must match a local model_runtime deployment")
    for target in matches:
        target["endpoint"] = pair[1]
    return result
