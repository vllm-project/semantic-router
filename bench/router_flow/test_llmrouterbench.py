"""Offline contracts for the LLMRouterBench handoff. No model or dataset downloads."""

from __future__ import annotations

import csv
import json
import sys
from types import SimpleNamespace

import pytest

from bench.router_flow import llmrouterbench as lrb

SEEDS = (42, 999, 2024, 2025, 3407)
MODELS = ["strong", "cheap", *(f"other-{i}" for i in range(11))]
DATASETS = [f"task-{i}" for i in range(10)]
POOL = ["cheap", "strong"]
HASH = "a" * 64


def generic_receipt(query, model, status="selected"):
    return {
        **query.key._asdict(),
        "request_sha256": query.request_sha256(),
        "policy": "generic",
        "selected_model": model,
        "selection_status": status,
        "config_hash": HASH,
    }


def row(index, model, prompt, split="test", dataset="task-0"):
    return SimpleNamespace(
        dataset_id=dataset,
        split=split,
        record_index=index,
        model_name=model,
        prompt=prompt,
        origin_query="shared origin",
        score=1.0,
        cost=0.25,
        prediction="private prediction",
        ground_truth="private answer",
    )


class Loader:
    """Stand in for the official split API, without reimplementing its shuffling."""

    def __init__(self):
        self.filters = {"models": MODELS, "datasets": DATASETS}
        self.train = [
            row(i, model, f"train-{i}", dataset=DATASETS[i % len(DATASETS)])
            for i, model in enumerate(MODELS)
        ]
        self.test = [
            row(41, "cheap", "same prompt"),
            row(41, "strong", "same prompt"),
            row(41, "strong", "same prompt", split="verified"),
            row(2, "cheap", "different prompt"),
            row(7, "cheap", "train-0", dataset="task-1"),
        ]
        self.calls = []

    def load_records_iter(self):
        yield from self.train
        yield from self.test

    def split_by_dataset_then_prompt(
        self, records, *, train_ratio, random_seed, ood_datasets
    ):
        self.calls.append((random_seed, train_ratio, ood_datasets))
        assert [(r.model_name, r.prompt) for r in records] == [
            (r.model_name, r.prompt) for r in self.train + self.test
        ]
        return records[: len(self.train)], records[len(self.train) :]


def test_five_official_splits_and_private_requests(tmp_path):
    loader = Loader()
    plan = tmp_path / "queries.jsonl"
    lrb.prepare(lrb.queries(loader, POOL), plan)
    assert loader.calls == [(seed, 0.7, []) for seed in SEEDS]
    rows = [json.loads(line) for line in plan.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {
            "seed": seed,
            "dataset": dataset,
            "split": split,
            "index": index,
            "request": {"prompt": prompt, "models": models},
        }
        for seed in SEEDS
        for dataset, split, index, prompt, models in [
            ("task-0", "test", 41, "same prompt", ["strong", "cheap"]),
            ("task-0", "verified", 41, "same prompt", ["strong"]),
            ("task-0", "test", 2, "different prompt", ["cheap"]),
            ("task-1", "test", 7, "train-0", ["cheap"]),
        ]
    ]


def test_training_smoke_uses_only_first_seed_and_cannot_be_exported(
    tmp_path, monkeypatch
):
    loader = Loader()
    plan = tmp_path / "training.jsonl"
    monkeypatch.setattr(lrb, "load_track", lambda _: loader)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llmrouterbench",
            "prepare",
            "--data",
            str(tmp_path),
            "--training-sample",
            "1",
            "--models",
            *POOL,
            "--output",
            str(plan),
        ],
    )
    lrb.main()
    assert loader.calls == [(42, 0.7, [])]
    # The source split name is independent of the official random split.
    sample = json.loads(plan.read_text(encoding="utf-8"))
    assert sample == {
        "seed": 42,
        "dataset": "task-0",
        "split": "test",
        "index": 0,
        "request": {"prompt": "train-0", "models": ["strong"]},
    }
    result = tmp_path / "smoke.jsonl"
    training = next(lrb.queries(Loader(), POOL, training=True))
    write_results(result, [generic_receipt(training, "strong")])
    with pytest.raises(ValueError, match="Missing selection"):
        lrb.export(
            lrb.queries(loader, POOL),
            result,
            HASH,
            tmp_path / "decisions.csv",
            generic=True,
        )


def test_each_seed_uses_its_own_held_out_keys():
    class ChangingSplit(Loader):
        def split_by_dataset_then_prompt(self, records, **kwargs):
            train, test = super().split_by_dataset_then_prompt(records, **kwargs)
            if kwargs["random_seed"] == SEEDS[1]:
                return train + test[-1:], test[:-1]
            return train, test

    questions = list(lrb.queries(ChangingSplit()))
    assert [q.key.seed for q in questions if q.key.dataset == "task-1"] == [
        42,
        2024,
        2025,
        3407,
    ]


CLAUDE = "claude-sonnet-4"
GPT = "gpt-5"
QWEN = "qwen3-235b-a22b-2507"


class VariantLoader(Loader):
    """Synthetic text with the two release IDs and their model partitions."""

    def __init__(self):
        super().__init__()
        models = [CLAUDE, GPT, QWEN, *MODELS[:10]]
        tasks = DATASETS[:8]
        self.filters = {"models": models, "datasets": [*tasks, "arenahard", "hle"]}
        self.train = [row(103, CLAUDE, "arena!", dataset="arenahard")]
        self.test = [row(1494, GPT, "a b", dataset="hle")]
        for model in models:
            if model != CLAUDE:
                self.test.append(row(103, model, "arena?", dataset="arenahard"))
            if model != GPT:
                self.train.append(row(1494, model, "a  b", dataset="hle"))
        self.train.extend(row(0, QWEN, name, dataset=name) for name in tasks)

    def split_by_dataset_then_prompt(self, records, **kwargs):
        train, test = super().split_by_dataset_then_prompt(records, **kwargs)
        if kwargs["random_seed"] == SEEDS[1]:
            # Both ArenaHard variants held out, both HLE variants in training.
            return train[1:] + test[:1], test[1:] + train[:1]
        return train, test


class CoverageLoader(VariantLoader):
    """The release partitions for the two collisions, plus one ordinary prompt."""

    def __init__(self):
        super().__init__()
        self.test.extend(row(21, model, "ordinary") for model in self.filters["models"])

    def split_by_dataset_then_prompt(self, records, **kwargs):
        train, test = super().split_by_dataset_then_prompt(records, **kwargs)
        # These are assignments of exact prompts, not a policy keyed on IDs.
        held_out = {
            42: {"arena?", "a b"},
            999: {"arena?", "arena!"},
            2024: {"arena?"},
            2025: {"arena!", "a b"},
            3407: set(),
        }[kwargs["random_seed"]] | {"ordinary"}
        return (
            [r for r in train + test if r.prompt not in held_out],
            [r for r in train + test if r.prompt in held_out],
        )


def test_audit_counts_both_variants_and_continues_after_a_binary_gap(
    tmp_path, monkeypatch
):
    loader = CoverageLoader()
    output = tmp_path / "audit.json"
    monkeypatch.setattr(lrb, "load_track", lambda _: loader)
    monkeypatch.setattr(
        sys, "argv", ["lrb", "audit", "--data", "fixture", "--output", str(output)]
    )
    lrb.main()
    raw = output.read_text(encoding="utf-8")
    report = json.loads(raw)
    assert loader.calls == [(seed, 0.7, []) for seed in SEEDS]
    # Each of the five splits holds out the 13-model ordinary prompt.
    # Three also have the 12-model twin, and four singleton rows remain.
    assert report["source_model_records"] == 13 + 13 + 8 + 13
    assert report["held_out_model_records"] == 5 * 13 + 3 * 12 + 4
    assert report["seed_source_ids"] == 12 - 1
    assert report["totals"] == {
        "held_out": 12,
        "both": 8,
        "gpt_only": 2,
        "qwen_only": 0,
        "neither": 2,
        "binary_eligible": 10,
        "coverage_aware_eligible": 12,
    }
    assert [
        (
            r["seed"],
            r["dataset"],
            r["split"],
            r["index"],
            r["available_models"],
            r["coverage_rule"],
        )
        for r in report["exceptions"]
    ] == [
        (42, "hle", "test", 1494, [GPT], "gpt_only"),
        (999, "arenahard", "test", 103, [CLAUDE], "claude_only"),
        (2025, "arenahard", "test", 103, [CLAUDE], "claude_only"),
        (2025, "hle", "test", 1494, [GPT], "gpt_only"),
    ]
    assert [r["seed"] for r in report["excluded_training_variants"]] == [
        42,
        42,
        2024,
        2025,
        2025,
    ]
    cells = {(r["seed"], r["dataset"]): r for r in report["by_seed_dataset"]}
    assert set(cells) == {(s, d) for s in SEEDS for d in loader.filters["datasets"]}
    assert cells[999, "arenahard"] == {
        "seed": 999,
        "dataset": "arenahard",
        "held_out": 2,
        "both": 1,
        "gpt_only": 0,
        "qwen_only": 0,
        "neither": 1,
        "binary_eligible": 1,
        "coverage_aware_eligible": 2,
    }
    for private in (
        "arena!",
        "arena?",
        "ordinary",
        "a  b",
        "private answer",
        "private prediction",
    ):
        assert private not in raw
    with pytest.raises(SystemExit):
        lrb.main()
    assert output.read_text(encoding="utf-8") == raw


def test_audit_keeps_repeated_text_and_rejects_false_claude_singleton():
    loader = CoverageLoader()
    loader.test.extend(
        [
            row(22, CLAUDE, "ordinary"),
            row(22, "cheap", "ordinary"),
            row(23, QWEN, "ordinary"),
        ]
    )
    report = lrb.audit(loader)
    assert report["totals"] == {
        "held_out": 22,
        "both": 8,
        "gpt_only": 2,
        "qwen_only": 5,
        "neither": 7,
        "binary_eligible": 15,
        "coverage_aware_eligible": 17,
    }
    assert {
        (r["index"], tuple(r["available_models"]), r["coverage_rule"])
        for r in report["exceptions"]
        if r["dataset"] == "task-0"
    } == {(22, (CLAUDE, "cheap"), "unavailable"), (23, (QWEN,), "qwen_only")}


def test_audit_aborts_on_prompt_leakage_without_publishing_a_partial_report(
    tmp_path, monkeypatch, capsys
):
    loader = VariantLoader()
    loader.test.append(row(73, GPT, "a  b", dataset="hle"))
    output = tmp_path / "audit.json"
    monkeypatch.setattr(lrb, "load_track", lambda _: loader)
    monkeypatch.setattr(
        sys, "argv", ["lrb", "audit", "--data", "fixture", "--output", str(output)]
    )
    with pytest.raises(SystemExit):
        lrb.main()
    assert "Prompt leakage" in capsys.readouterr().err
    assert not output.exists()


def test_audit_detects_a_split_that_replaces_a_row_without_changing_its_size():
    class LostRow(CoverageLoader):
        def split_by_dataset_then_prompt(self, records, **kwargs):
            train, test = super().split_by_dataset_then_prompt(records, **kwargs)
            # A valid-looking model record moves to a different source ID.
            test[-1] = test[-1]._replace(record_index=43)
            return train, test

    with pytest.raises(ValueError, match="partition"):
        lrb.audit(LostRow())


@pytest.mark.parametrize(
    "loss", ["file", "record", "substitution", "duplicate", "split", "none"]
)
def test_pinned_loader_catches_silent_losses_before_any_split(
    monkeypatch, tmp_path, loss
):
    # The upstream iterator may log a bad file and continue. Losing one cell
    # here still leaves every dataset and every model in the global sets.
    source = Loader()
    source.filters = {
        "datasets": [*DATASETS[:8], "gpqa", "tau2"],
        "models": [GPT, QWEN, "gpt-5-chat", *MODELS[:10]],
    }
    source.train = [
        row(i, model, f"{dataset}-{i}", dataset=dataset)
        for dataset in source.filters["datasets"]
        for model in source.filters["models"]
        if (dataset, model) != ("tau2", "gpt-5-chat")
        for i in range(2)
    ]
    # Scale the published file sizes to two IDs per dataset.
    monkeypatch.setattr(
        lrb, "RELEASE_SIZES", {(d, "test"): 2 for d in source.filters["datasets"]}
    )
    if loss == "file":
        source.train = [
            r for r in source.train if (r.dataset_id, r.model_name) != ("gpqa", QWEN)
        ]
    elif loss == "record":
        source.train.pop()
    elif loss == "duplicate":
        source.train.append(source.train[-1])
    elif loss == "substitution":
        next(
            r for r in source.train if r.dataset_id == "gpqa" and r.model_name == QWEN
        ).record_index = 7
    elif loss == "split":
        for r in source.train:
            if r.dataset_id == "gpqa":
                r.split = "verified"
    source.test = [r for r in source.train if r.record_index == 1]
    source.train = [r for r in source.train if r.record_index != 1]
    module = SimpleNamespace(
        __file__=str(tmp_path / "baselines" / "data_loader.py"),
        BaselineDataLoader=lambda **_: source,
    )
    monkeypatch.setitem(sys.modules, "baselines", SimpleNamespace(data_loader=module))
    track = lrb.load_track(tmp_path)
    if loss == "none":
        assert len(lrb._records(track)) == len(source.train) + len(source.test)
    else:
        with pytest.raises(ValueError, match="inventory"):
            lrb.prepare(lrb.queries(track), tmp_path / "plan", coverage_aware=True)
        assert not (tmp_path / "plan").exists()
    assert not source.calls


def test_coverage_plan_keeps_only_the_four_unique_candidate_cases(
    tmp_path, monkeypatch, capsys
):
    plan = tmp_path / "requests"
    loader = CoverageLoader()
    monkeypatch.setattr(lrb, "load_track", lambda _: loader)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lrb",
            "prepare",
            "--data",
            str(tmp_path),
            "--coverage-aware",
            "--output",
            str(plan),
        ],
    )
    lrb.main()
    assert loader.calls == [(seed, 0.7, []) for seed in SEEDS]
    excluded = capsys.readouterr().err.splitlines()
    assert [sum(f"seed={seed}," in line for line in excluded) for seed in SEEDS] == [
        2,
        0,
        1,
        2,
        0,
    ]
    rows = [json.loads(line) for line in plan.read_text().splitlines()]
    assert all(r["policy"] == "d3-lite-coverage" for r in rows)
    assert {
        (r["seed"], r["dataset"], r["split"], r["index"], *r["request"]["models"])
        for r in rows
        if len(r["request"]["models"]) == 1
    } == {
        (42, "hle", "test", 1494, GPT),
        (999, "arenahard", "test", 103, CLAUDE),
        (2025, "arenahard", "test", 103, CLAUDE),
        (2025, "hle", "test", 1494, GPT),
    }
    assert [sum(r["seed"] == seed for r in rows) for seed in SEEDS] == [3, 3, 2, 3, 1]
    assert all(
        r["request"]["models"] == [GPT, QWEN]
        for r in rows
        if r["request"]["prompt"] in ("ordinary", "arena?")
    )
    assert {
        r["request"]["prompt"]
        for r in rows
        if r["seed"] == SEEDS[1] and r["dataset"] == "arenahard"
    } == {"arena?", "arena!"}


def test_coverage_never_promotes_claude_after_subsetting(tmp_path):
    plan = tmp_path / "plan"
    loader = CoverageLoader()
    loader.test.extend([row(22, CLAUDE, "ordinary"), row(22, "cheap", "ordinary")])
    with pytest.raises(ValueError, match=r"No eligible candidate.*22"):
        lrb.prepare(lrb.queries(loader), plan, coverage_aware=True)
    assert not plan.exists()


@pytest.mark.parametrize("command", ["prepare", "export"])
def test_coverage_rejects_manual_subsets_before_loading(
    command, tmp_path, monkeypatch, capsys
):
    args = [
        "lrb",
        command,
        "--data",
        str(tmp_path),
        "--models",
        CLAUDE,
        "--coverage-aware",
        "--output",
        str(tmp_path / "unused"),
    ]
    if command == "export":
        args.extend(["--results", "unused", "--config-hash", "unused"])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(lrb, "load_track", lambda _: pytest.fail("unexpected load"))
    with pytest.raises(SystemExit):
        lrb.main()
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.mark.parametrize(
    "edit",
    [
        {"policy": "default"},
        {"eligibility": "gpt_only", "routing_decision": "gpt_only"},
        {"depth": None},
        {"depth": 0.59},
        {
            "selected_model": CLAUDE,
            "eligibility": "claude_only",
            "routing_decision": "claude_only",
        },
    ],
)
def test_coverage_export_rechecks_the_source_and_native_decision(tmp_path, edit):
    source = lrb.Query(
        lrb.Key(42, "task-0", "test", 21), "ordinary", (CLAUDE, QWEN, GPT)
    )
    receipt = {
        **source.key._asdict(),
        "request_sha256": source.for_policy(coverage_aware=True).request_sha256(),
        "policy": "d3-lite-coverage",
        "eligibility": "pair",
        "selected_model": GPT,
        "selection_status": "selected",
        "selection_method": "single",
        "routing_decision": "cloud_frontier_reasoning",
        "depth": 0.6,
        "config_hash": HASH,
    }
    results, output = tmp_path / "results", tmp_path / "decisions.csv"
    write_results(results, [receipt | edit])
    with pytest.raises(ValueError, match="task-0"):
        lrb.export([source], results, HASH, output, coverage_aware=True)
    assert not output.exists()
    write_results(results, [receipt])
    with pytest.raises(ValueError, match="policy"):
        lrb.export([source], results, HASH, output)
    assert not output.exists()


def test_exclude_only_overlapping_training_ids_before_sampling(tmp_path, capsys):
    loader = VariantLoader()
    sample = tmp_path / "training.jsonl"
    lrb.prepare(lrb.queries(loader, [GPT, QWEN], training=True), sample)
    rows = [json.loads(line) for line in sample.read_text().splitlines()]
    assert [r["dataset"] for r in rows] == DATASETS[:8]
    assert all(r["request"]["models"] == [QWEN] for r in rows)
    assert loader.calls == [(42, 0.7, [])]
    log = capsys.readouterr().err
    assert "42" in log and "arenahard" in log and "103" in log
    assert "hle" in log and "1494" in log
    assert "arena!" not in log and "a  b" not in log


def test_variant_candidates_come_only_from_held_out_prompt(tmp_path):
    loader = VariantLoader()
    questions = lrb.queries(loader, [GPT, QWEN])
    assert next(questions) == lrb.Query(lrb.Key(42, "hle", "test", 1494), "a b", (GPT,))
    assert next(questions) == lrb.Query(
        lrb.Key(42, "arenahard", "test", 103), "arena?", (GPT, QWEN)
    )
    # The other ArenaHard prompt in seed 999 has only Claude. Never borrow
    # a model from its namesake or silently reduce the held-out set.
    plan = tmp_path / "plan.jsonl"
    with pytest.raises(
        ValueError, match=r"No eligible candidate.*999.*arenahard.*103.*claude-sonnet-4"
    ):
        lrb.prepare(lrb.queries(loader, [GPT, QWEN]), plan)
    assert not plan.exists()


def test_keep_two_held_out_variants_and_match_by_selected_model(tmp_path):
    loader = VariantLoader()
    questions = list(lrb.queries(loader))
    assert loader.calls == [(seed, 0.7, []) for seed in SEEDS]
    assert len(questions) == 2 * len(SEEDS)
    twins = [q for q in questions if q.key.seed == SEEDS[1]]
    assert [q.prompt for q in twins] == ["arena?", "arena!"]
    assert twins[0].key == twins[1].key == lrb.Key(999, "arenahard", "test", 103)
    assert twins[1].candidates == (CLAUDE,)
    assert CLAUDE not in twins[0].candidates
    assert all(q.candidates == (GPT,) for q in questions if q.key.dataset == "hle")
    choices = [generic_receipt(q, q.candidates[0]) for q in questions]
    results, output = tmp_path / "results", tmp_path / "decisions.csv"
    write_results(results, reversed(choices))
    lrb.export(lrb.queries(loader), results, HASH, output, generic=True)
    with output.open(newline="") as stream:
        exported = list(csv.reader(stream))
    assert exported[0] == ["seed", "dataset", "index", "model", "split"]
    assert [r for r in exported if r[0] == "999"] == [
        ["999", "arenahard", "103", GPT, "test"],
        ["999", "arenahard", "103", CLAUDE, "test"],
    ]
    assert len(exported) == 1 + len(questions)
    # Two different choices for the same variant cannot cover the other one.
    next(r for r in choices if r["selected_model"] == CLAUDE)["selected_model"] = QWEN
    write_results(results, choices)
    bad = tmp_path / "invalid.csv"
    with pytest.raises(ValueError, match="Duplicate selection"):
        lrb.export(lrb.queries(loader), results, HASH, bad, generic=True)
    assert not bad.exists()


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize(
    ("extra", "error"),
    [
        (row(1494, QWEN, "a b", dataset="hle"), "Duplicate model"),
        (row(103, CLAUDE, "arena!", dataset="arenahard"), "Prompt leakage"),
        (row(73, GPT, "a  b", dataset="hle"), "Prompt leakage"),
    ],
)
def test_variant_filter_cannot_hide_corruption(extra, error, training):
    loader = VariantLoader()
    loader.test.append(extra)
    with pytest.raises(ValueError, match=error):
        list(lrb.queries(loader, training=training))


def test_unknown_variant_on_a_known_id_is_rejected():
    loader = VariantLoader()
    loader.train[1].prompt = "unexpected third prompt"
    with pytest.raises(ValueError, match="Conflicting prompts"):
        list(lrb.queries(loader))


def test_validate_full_partition_before_filtering_candidates_or_training_ids():
    loader = VariantLoader()
    # This model remains in the track but loses a row that would be excluded.
    loader.train = [r for r in loader.train if r.model_name != "other-0"]
    with pytest.raises(ValueError, match=r"Unexpected model coverage.*hle"):
        next(lrb.queries(loader, [GPT, QWEN], training=True))


def test_variant_handling_depends_on_actual_split_and_not_model_preference():
    loader = VariantLoader()
    # Put the 12-model HLE variant on the held-out side instead.
    hle_train = [r for r in loader.train if r.dataset_id == "hle"]
    loader.train = [r for r in loader.train if r.dataset_id != "hle"]
    loader.train.append(loader.test.pop(0))
    loader.test = hle_train + loader.test
    assert next(lrb.queries(loader, [GPT, QWEN])) == lrb.Query(
        lrb.Key(42, "hle", "test", 1494), "a  b", (QWEN,)
    )
    assert all(q.key.dataset != "hle" for q in lrb.queries(loader, training=True))


def test_training_choice_cannot_fill_a_held_out_variant(tmp_path):
    held = next(lrb.queries(VariantLoader(), [GPT, QWEN]))
    assert held.candidates == (GPT,)
    results, output = tmp_path / "wrong-side.jsonl", tmp_path / "decisions.csv"
    training = held._replace(prompt="a  b", candidates=(QWEN,))
    write_results(results, [generic_receipt(training, QWEN, "fallback")])
    with pytest.raises(ValueError, match=r"Missing selection.*hle.*1494.*gpt-5"):
        lrb.export([held], results, HASH, output, generic=True)
    assert not output.exists()


@pytest.mark.parametrize(
    ("extra", "error"),
    [
        (row(41, "cheap", "same prompt"), "Duplicate model"),
        (row(41, "other-0", "conflict"), "Conflicting prompts"),
        (row(42, "strong", "train-0"), "Prompt leakage"),
        (row(0, "strong", "new prompt"), "Question leakage"),
        (row(42, "other-0", "out of pool"), "No eligible candidate"),
        (row(43, "cheap", ""), "Invalid question"),
        (row(-1, "cheap", "bad index"), "Invalid question"),
    ],
)
def test_bad_records_do_not_leave_partial_requests(extra, error, tmp_path):
    loader = Loader()
    loader.test.append(extra)
    plan = tmp_path / "queries.jsonl"
    with pytest.raises(ValueError, match=error):
        lrb.prepare(lrb.queries(loader, POOL), plan)
    assert not plan.exists()


@pytest.mark.parametrize("pool", [[], ["cheap", "cheap"], ["unknown"]])
def test_reject_invalid_subset(pool):
    with pytest.raises(ValueError, match="distinct model IDs"):
        list(lrb.queries(Loader(), pool))


@pytest.mark.parametrize(
    ("missing", "error"),
    [("other-10", "Model coverage"), ("other-7", "Dataset coverage")],
)
def test_check_full_track_before_applying_subset(missing, error):
    loader = Loader()
    loader.train = [r for r in loader.train if r.model_name != missing]
    with pytest.raises(ValueError, match=error):
        list(lrb.queries(loader, POOL))
    assert not loader.calls


def selections():
    return [
        generic_receipt(
            q, q.candidates[-1], "fallback" if q.key.split == "verified" else "selected"
        )
        for q in lrb.queries(Loader(), POOL)
    ]


def write_results(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_export_rebuilds_keys_and_joins_out_of_order(tmp_path, monkeypatch, capsys):
    results = tmp_path / "results.jsonl"
    output = tmp_path / "decisions.csv"
    write_results(results, reversed(selections()))
    loader = Loader()
    monkeypatch.setattr(lrb, "load_track", lambda _: loader)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llmrouterbench",
            "export",
            "--data",
            str(tmp_path),
            "--models",
            *POOL,
            "--config-hash",
            HASH,
            "--generic",
            "--results",
            str(results),
            "--output",
            str(output),
        ],
    )
    lrb.main()
    assert loader.calls == [(seed, 0.7, []) for seed in SEEDS]
    with output.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["seed", "dataset", "index", "model", "split"]
        assert list(reader) == [
            {
                "seed": str(r["seed"]),
                "dataset": r["dataset"],
                "index": str(r["index"]),
                "model": r["selected_model"],
                "split": r["split"],
            }
            for r in selections()
        ]
    summary = capsys.readouterr().out.splitlines()
    assert "42 task-0 cheap selected 2" in summary
    assert "42 task-0 strong fallback 1" in summary


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda rows: rows.pop(), "Missing selection"),
        (lambda rows: rows.append(rows[0]), "Duplicate selection"),
        (lambda rows: rows.append({**rows[0], "index": 99}), "Unexpected selection"),
        (lambda rows: rows[-1].update(selected_model="strong"), "Unavailable model"),
        (lambda rows: rows[0].update(selected_model="other-0"), "Unavailable model"),
        (
            lambda rows: rows[0].update(selection_status="unavailable"),
            "No final selection",
        ),
        (lambda rows: rows[0].update(config_hash="changed"), "Config hash mismatch"),
        (lambda rows: rows[0].pop("request_sha256"), "Missing request fingerprint"),
        (lambda rows: rows[0].update(request_sha256="b" * 64), "fingerprint mismatch"),
        (lambda rows: rows[0].update(policy="default"), "generic policy"),
        (lambda rows: rows[0].update(seed=0), "Invalid key"),
        (lambda rows: rows[0].update(index=41.0), "Invalid key"),
        (lambda rows: rows[0].pop("split"), "Invalid key"),
    ],
)
def test_reject_invalid_export(change, error, tmp_path):
    rows = selections()
    change(rows)
    results = tmp_path / "results.jsonl"
    write_results(results, rows)
    output = tmp_path / "decisions.csv"
    with pytest.raises(ValueError, match=error):
        lrb.export(lrb.queries(Loader(), POOL), results, HASH, output, generic=True)
    assert not output.exists()


def test_existing_output_stays_intact(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text("previous run", encoding="utf-8")
    with pytest.raises(FileExistsError):
        lrb.prepare(lrb.queries(Loader()), path)
    assert path.read_text(encoding="utf-8") == "previous run"


def test_export_never_infers_generic_mode_from_receipts(tmp_path):
    results, output = tmp_path / "inputs", tmp_path / "output"
    write_results(results, selections())
    with pytest.raises(ValueError, match="policy"):
        lrb.export(lrb.queries(Loader(), POOL), results, HASH, output)
    with pytest.raises(ValueError, match="coverage"):
        lrb.export([], results, HASH, output, generic=True, coverage_aware=True)
    assert not output.exists()


def test_generic_cannot_disable_coverage_checks(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(lrb, "load_track", lambda _: pytest.fail("unexpected load"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lrb",
            "export",
            "--generic",
            "--coverage-aware",
            "--data",
            "data",
            "--output",
            str(tmp_path / "out"),
            "--config-hash",
            HASH,
            "--results",
            "in",
        ],
    )
    with pytest.raises(SystemExit):
        lrb.main()
    assert "--generic cannot be used with --coverage-aware" in capsys.readouterr().err
