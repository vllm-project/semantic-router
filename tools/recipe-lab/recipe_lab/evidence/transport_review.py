"""Verify a pinned, pair-specific review of development transport differences."""

from recipe_lab.core.loop_evidence import check, digest, pinned_file, sha
from recipe_lab.evidence.schedule import canonical, meaningful, parse

SCHEMA = "recipe-lab-transport-review-v1"
_TRANSPORT = ("batch_adapter_sha256", "client_manifest_sha256")
_PROVENANCE = ("experiment_date", "sr_source")


def _without(values, keys):
    return canonical({k: v for k, v in values.items() if k not in keys})


def _artifacts(side, measurement, client_file):
    check(
        isinstance(side, dict)
        and set(side) == {"measurement", "adapter", "client"}
        and side["measurement"] == measurement["record_id"]
        and measurement["split"] == "dev",
        "transport review requires the declared development measurements",
    )
    adapter, client = side["adapter"], side["client"]
    check(
        isinstance(adapter, dict)
        and client_file in adapter
        and all(meaningful(k) and sha(v) for k, v in adapter.items())
        and isinstance(client, dict)
        and set(client).difference(_PROVENANCE),
        "incomplete transport inventory",
    )
    client_bytes = canonical(client).encode()
    check(
        adapter[client_file] in (digest(client_bytes), digest(client_bytes + b"\n")),
        "client inventory differs from the reviewed adapter",
    )
    batch = digest(canonical(adapter).encode())
    for case in measurement["cases"].values():
        controls = case["controls"]
        check(
            controls.get("batch_adapter_sha256") == batch
            and controls.get("client_manifest_sha256") == adapter[client_file],
            "review inventory differs from recorded transport",
        )
        for key in ("runner_sha256", "adapter_sha256", "dataset_sha256"):
            sha(controls.get(key))
        for key in ("instruction_sha256", "judge_sha256"):
            sha(controls.get("case", {}).get(key))
    return adapter, client


def verify(folder, ref, parent, baseline):
    """Bind an operator's file review to both original receipts, without editing either."""
    check(
        folder is not None and isinstance(ref, dict) and set(ref) == {"file", "sha256"},
        "pin a sibling transport review file",
    )
    review = parse(pinned_file(folder, ref["file"], ref["sha256"]))
    check(
        isinstance(review, dict)
        and set(review) == {"schema", "client_file", "parent", "baseline", "changes"}
        and review["schema"] == SCHEMA
        and meaningful(review["client_file"])
        and isinstance(review["changes"], dict),
        "invalid transport review",
    )
    name = review["client_file"]
    a, original = _artifacts(review["parent"], parent, name)
    b, direct = _artifacts(review["baseline"], baseline, name)
    check(
        _without(original, _PROVENANCE) == _without(direct, _PROVENANCE),
        "client execution settings differ",
    )
    changed = {k for k in a if a[k] != b.get(k)}
    check(
        a.keys() == b.keys()
        and changed
        and set(a).difference(changed, {name})
        and set(review["changes"]) == changed - {name}
        and all(meaningful(v) for v in review["changes"].values()),
        "review each changed adapter file and retain a shared inventory",
    )
    cases = parent["cases"]
    check(
        cases and cases.keys() == baseline["cases"].keys(),
        "transport review requires identical development tasks",
    )
    controls = {}
    for task, case in cases.items():
        expected = case["controls"]
        observed = baseline["cases"][task]["controls"]
        check(
            _without(expected, _TRANSPORT) == _without(observed, _TRANSPORT),
            "different task or execution controls outside transport",
        )
        controls[task] = digest(canonical(expected).encode())
    return {
        "sha256": ref["sha256"],
        "parent": parent["record_id"],
        "baseline": baseline["record_id"],
        "changed_files": sorted(changed),
        "parent_controls_sha256": controls,
    }


def comparison_controls(item):
    if "transport_review" in item:
        return item["transport_review"]["parent_controls_sha256"]
    return item["task_controls_sha256"]


def matches(item, reference, candidate):
    """Check every physical attempt against its own side of the reviewed pair."""
    return item["transport_review"]["baseline"] == item["measurement"] and all(
        row["task"] in expected and row.get("controls_sha256") == expected[row["task"]]
        for attempts, expected in (
            (reference, item["task_controls_sha256"]),
            (candidate, comparison_controls(item)),
        )
        for row in attempts
    )
