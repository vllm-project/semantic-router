"""Audit, prepare and verify single-choice runs for LLMRouterBench Performance-Cost."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from itertools import chain, islice
from pathlib import Path
from typing import NamedTuple, TextIO

SEEDS = (42, 999, 2024, 2025, 3407)
TRAIN_RATIO = 0.7
TRACK = "baseline_config_performance_cost.yaml"
TRACK_SIZE = (10, 13)
# Source IDs per model file in the pinned 374c6173 release, before the
# prompt split. These are input sizes, independent of the held-out results.
RELEASE_SIZES = {
    ("aime", "hybrid"): 60,
    ("arenahard", "test"): 750,
    ("gpqa", "test"): 198,
    ("hle", "test"): 2_158,
    ("livecodebench", "test"): 1_055,
    ("livemathbench", "test"): 121,
    ("mmlupro", "test_3000"): 3_000,
    ("simpleqa", "test"): 4_326,
    ("swe-bench", "verified"): 500,
    ("tau2", "test"): 278,
}
GPT = "gpt-5"
QWEN = "qwen3-235b-a22b-2507"
CLAUDE = "claude-sonnet-4"
PAIR_ROUTES = {"cloud_frontier_reasoning": GPT, "local_standard": QWEN}
PRIMARY_MODELS = frozenset(PAIR_ROUTES.values())
DEPTH_THRESHOLD = 0.6
BINARY_RECIPE = "default"
COVERAGE_RECIPE = "d3-lite-coverage"
GENERIC_POLICY = "generic"
SINGLE_ROUTES = {GPT: "gpt_only", QWEN: "qwen_only", CLAUDE: "claude_only"}

# In release 374c6173 these source IDs each have two exact prompts. The
# named model is the only one with its variant. See the coverage notes in
# https://github.com/ynulihao/LLMRouterBench/issues/8.
_SINGLETONS = {
    ("arenahard", "test", 103): CLAUDE,
    ("hle", "test", 1494): GPT,
}


class Record(NamedTuple):
    """The official splitter only needs these fields. Discard answers on load."""

    dataset_id: str
    split: str
    record_index: int
    model_name: str
    prompt: str


class Key(NamedTuple):
    seed: int
    dataset: str
    split: str
    index: int

    @property
    def singleton(self) -> str | None:
        return _SINGLETONS.get((self.dataset, self.split, self.index))

    def decision_key(self, models: tuple[str, ...]) -> tuple[Key, str | None]:
        """The candidate set and any valid choice identify the same variant."""
        single = self.singleton
        if single is not None and single in models:
            if len(models) != 1:
                raise ValueError(f"Mixed prompt variants at {self}")
            return self, single
        return self, None


class Query(NamedTuple):
    key: Key
    prompt: str
    candidates: tuple[str, ...]

    def eligible_models(self) -> tuple[str, ...]:
        """Apply the frozen policy to the full set, including an empty result."""
        if self.candidates == (CLAUDE,):
            return self.candidates
        return tuple(m for m in self.candidates if m in PRIMARY_MODELS)

    def for_policy(self, *, coverage_aware: bool) -> Query:
        """A plan or export must stop at a gap, even though an audit can continue."""
        if not coverage_aware:
            return self
        eligible = self.eligible_models()
        if eligible:
            return self._replace(candidates=eligible)
        raise ValueError(
            f"No eligible candidate at {self.key}, available {self.candidates}"
        )

    def request_sha256(self) -> str:
        """Bind a private receipt to the key, exact prompt and effective model set."""
        payload = json.dumps(
            [self.key, self.prompt, sorted(self.candidates)],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def eligibility(candidates: tuple[str, ...]) -> str:
    """The only request metadata the coverage recipe may receive."""
    if (
        len(candidates) == len(PRIMARY_MODELS)
        and frozenset(candidates) == PRIMARY_MODELS
    ):
        return "pair"
    if len(candidates) == 1 and candidates[0] in SINGLE_ROUTES:
        return SINGLE_ROUTES[candidates[0]]
    raise ValueError("Invalid coverage candidate set")


def validate_config_hash(config_hash: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", config_hash):
        raise ValueError("Expected a lowercase SHA-256 active runtime hash")


def frozen_choice(row: dict, *, coverage_aware: bool) -> tuple[str, ...]:
    """Apply the same decision checks to live Preview output and saved receipts."""
    expected = COVERAGE_RECIPE if coverage_aware else BINARY_RECIPE
    if row.get("policy") != expected or ("eligibility" in row) != coverage_aware:
        raise ValueError("Preview policy or eligibility mismatch")
    tag = row.get("eligibility", "pair")
    model, status = row["selected_model"], row["selection_status"]
    method = row.get("selection_method")
    decision = row.get("routing_decision")
    depth = row.get("depth")
    if type(depth) not in (int, float) or not 0 <= depth <= 1:
        raise ValueError("Missing or invalid systemone:depth value")
    if status == "fallback":
        if tag != "pair" or decision != "" or model != QWEN or method != "default":
            raise ValueError("Unexpected Preview fallback")
    elif status != "selected" or method != "single":
        raise ValueError("Unexpected Preview selection method")
    elif not isinstance(model, str):
        raise ValueError("Unexpected Preview decision or model")
    elif tag != "pair":
        if (
            not isinstance(tag, str)
            or decision != tag
            or SINGLE_ROUTES.get(model) != tag
        ):
            raise ValueError("Expected an explicit single-candidate decision")
    elif (
        not isinstance(decision, str)
        or PAIR_ROUTES.get(decision) != model
        or (depth >= DEPTH_THRESHOLD) != (model == GPT)
    ):
        raise ValueError("Unexpected Preview decision or model")
    return (model, status, tag) if coverage_aware else (model, status)


class _PublishedTrack:
    """Check the pinned release even when the upstream iterator skips a file."""

    def __init__(self, loader):
        self._loader = loader
        self.filters = loader.filters
        self.split_by_dataset_then_prompt = loader.split_by_dataset_then_prompt

    def load_records_iter(self):
        # Count source IDs before splitting by prompt. Each of the two
        # collisions has the complete model set across its two variants.
        inventory = defaultdict(set)
        for row in self._loader.load_records_iter():
            key = row.dataset_id, row.split, row.record_index
            if row.model_name in inventory[key]:
                raise ValueError(f"Duplicate model in release inventory at {key}")
            inventory[key].add(row.model_name)
            yield row

        sizes = Counter((dataset, split) for dataset, split, _ in inventory)
        for source in sorted(sizes.keys() | RELEASE_SIZES.keys()):
            expected_size = RELEASE_SIZES.get(source, 0)
            if sizes[source] != expected_size:
                raise ValueError(
                    f"Release inventory for {source} has {sizes[source]} source IDs, "
                    f"expected {expected_size}. Check the archive and loader diagnostics."
                )
        models = set(self.filters["models"])
        # In 374c6173 GPT-5 Chat has no tau2 file. GPT-5 itself is present.
        tau2_models = models - {"gpt-5-chat"}
        for (dataset, split, index), available in inventory.items():
            expected = tau2_models if dataset == "tau2" else models
            if available != expected:
                raise ValueError(
                    f"Unexpected model inventory at {dataset}/{split}/{index}. "
                    f"Missing {sorted(expected - available)}, extra {sorted(available - expected)}."
                )


def load_track(data: Path):
    # Keep the benchmark's optional ML dependencies out of Router and CI imports.
    try:
        from baselines import data_loader  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            f"Cannot import the official LLMRouterBench loader ({exc}). "
            "Use its environment and add its checkout to PYTHONPATH."
        ) from exc

    config = Path(data_loader.__file__).resolve().parents[1] / "config" / TRACK
    loader = data_loader.BaselineDataLoader(config_path=str(config))
    loader.results_dir = data
    return _PublishedTrack(loader)


def _records(loader) -> list[Record]:
    # Keep one entry per original row, in loader order. In particular, never
    # pre-filter the records to the policy's subset before the official split.
    # A long prompt can occur once per model. Share its text without merging IDs.
    prompts: dict[str, str] = {}
    records = [
        Record(
            r.dataset_id,
            r.split,
            r.record_index,
            r.model_name,
            prompts.setdefault(r.prompt, r.prompt),
        )
        for r in loader.load_records_iter()
    ]
    datasets = set(loader.filters["datasets"])
    models = set(loader.filters["models"])
    if (len(datasets), len(models)) != TRACK_SIZE:
        raise ValueError(f"Expected the Performance-Cost track in {TRACK}")
    if {r.dataset_id for r in records} != datasets:
        raise ValueError("Dataset coverage differs from the track")
    if {r.model_name for r in records} != models:
        raise ValueError("Model coverage differs from the track")
    return records


def _groups(records: Iterable[Record], seed: int) -> dict[Key, dict[str, str]]:
    groups: dict[Key, dict[str, str]] = {}
    for row in records:
        key = Key(seed, row.dataset_id, row.split, row.record_index)
        if (
            not row.split
            or type(row.record_index) is not int
            or row.record_index < 0
            or not row.prompt
        ):
            raise ValueError(f"Invalid question at {key}")
        group = groups.setdefault(key, {})
        if row.model_name in group:
            raise ValueError(f"Duplicate model record at {key}")
        if group and next(iter(group.values())) != row.prompt and not key.singleton:
            raise ValueError(f"Conflicting prompts at {key}")
        group[row.model_name] = row.prompt
    return groups


def _isolate_variants(
    train: dict[Key, dict[str, str]],
    test: dict[Key, dict[str, str]],
    seed: int,
    models: list[str],
) -> None:
    """Remove overlapping training variants only after verifying the model sets."""
    for source, single in _SINGLETONS.items():
        key = Key(seed, *source)
        training, held_out = train.get(key, {}), test.get(key, {})
        if not training and not held_out:
            continue
        if training.keys() & held_out.keys():
            raise ValueError(f"Duplicate model record at {key}")
        # This copy is only for validation. Candidate lists always come
        # from the original partition and the exact prompt within it.
        combined = training | held_out
        if single not in combined or combined.keys() != set(models):
            raise ValueError(f"Unexpected model coverage for prompt variants at {key}")
        singleton_prompt = combined.pop(single)
        others = set(combined.values())
        if len(others) != 1 or singleton_prompt in others:
            raise ValueError(f"Conflicting prompts at {key}")
        if training and held_out:
            del train[key]
            print(f"Excluded overlapping training variant at {key}", file=sys.stderr)

    if not train.keys().isdisjoint(test):
        raise ValueError(f"Question leakage for seed {seed}")


def _split(
    loader, records: list[Record], seed: int
) -> tuple[list[Record], list[Record]]:
    train, test = loader.split_by_dataset_then_prompt(
        records, train_ratio=TRAIN_RATIO, random_seed=seed, ood_datasets=[]
    )
    if not train or not test or len(train) + len(test) != len(records):
        raise ValueError(f"Incomplete split for seed {seed}")
    train_prompts = {(r.dataset_id, r.prompt) for r in train}
    if any((r.dataset_id, r.prompt) in train_prompts for r in test):
        raise ValueError(f"Prompt leakage for seed {seed}")
    return train, test


def _split_queries(
    seed: int,
    train: list[Record],
    test: list[Record],
    models: list[str],
    *,
    pool: list[str] | None = None,
    training: bool = False,
) -> Iterator[Query]:
    train_groups, test_groups = _groups(train, seed), _groups(test, seed)
    _isolate_variants(train_groups, test_groups, seed, models)
    groups = train_groups if training else test_groups
    if not groups:
        raise ValueError(f"No isolated training questions for seed {seed}")
    for key, group in groups.items():
        for prompt in dict.fromkeys(group.values()):
            candidates = tuple(m for m in (pool or models) if group.get(m) == prompt)
            if not candidates:
                available = [m for m, text in group.items() if text == prompt]
                raise ValueError(
                    f"No eligible candidate at {key}, available {available}"
                )
            yield Query(key, prompt, candidates)


def queries(
    loader, models: list[str] | None = None, *, training: bool = False
) -> Iterator[Query]:
    """Yield held-out questions, or seed 42 training questions for smoke checks."""
    pool = loader.filters["models"]
    if models is not None:
        if (
            not models
            or len(set(models)) != len(models)
            or not set(models) <= set(pool)
        ):
            raise ValueError("Expected distinct model IDs from the track")
        pool = [m for m in pool if m in models]

    records = _records(loader)
    seeds = SEEDS[:1] if training else SEEDS
    for seed in seeds:
        train, test = _split(loader, records, seed)
        yield from _split_queries(
            seed, train, test, loader.filters["models"], pool=pool, training=training
        )


def _audit_counts(rules: Counter) -> dict[str, int]:
    held_out = rules.total()
    binary = rules["pair"] + rules["gpt_only"] + rules["qwen_only"]
    return {
        "held_out": held_out,
        "both": rules["pair"],
        "gpt_only": rules["gpt_only"],
        "qwen_only": rules["qwen_only"],
        "neither": held_out - binary,
        "binary_eligible": binary,
        "coverage_aware_eligible": held_out - rules["unavailable"],
    }


def audit(loader) -> dict:
    """Account for every held-out model row without emitting prompts or decisions."""
    records = _records(loader)
    models = loader.filters["models"]
    if not PRIMARY_MODELS | {CLAUDE} <= set(models):
        raise ValueError("Audit requires the exact GPT-5, Qwen and Claude model IDs")

    original = Counter(records)
    totals = Counter()
    cells, exceptions, excluded = [], [], []
    held_out_records = 0
    seed_source_ids = 0
    for seed in SEEDS:
        train, test = _split(loader, records, seed)
        if Counter(chain(train, test)) != original:
            raise ValueError(
                f"Source records differ from the partition for seed {seed}"
            )

        # Check the adapter against the raw split independently of its grouping
        # and variant keys. Each (source, exact prompt, model) must match once.
        remaining = set(test)
        held_out_records += len(test)
        seen = set()
        counts = {dataset: Counter() for dataset in loader.filters["datasets"]}
        for query in _split_queries(seed, train, test, models):
            key = query.key
            seen.add(key)
            for model in query.candidates:
                row = Record(key.dataset, key.split, key.index, model, query.prompt)
                if row not in remaining:
                    raise ValueError(f"Unmatched or repeated model record at {key}")
                remaining.remove(row)

            eligible = query.eligible_models()
            rule = eligibility(eligible) if eligible else "unavailable"
            counts[key.dataset][rule] += 1
            if rule != "pair":
                exceptions.append(
                    {
                        **key._asdict(),
                        "available_models": list(query.candidates),
                        "coverage_rule": rule,
                    }
                )
        if remaining:
            raise ValueError(f"Missing held-out model records for seed {seed}")

        # Only the validated two-variant IDs may span both sides. The adapter
        # excludes their training variants and keeps both held-out twins.
        training_ids = {Key(seed, r.dataset_id, r.split, r.record_index) for r in train}
        excluded.extend(key._asdict() for key in sorted(seen & training_ids))
        seed_source_ids += len(seen)
        for dataset, counts_by_rule in counts.items():
            totals.update(counts_by_rule)
            cells.append(
                {"seed": seed, "dataset": dataset, **_audit_counts(counts_by_rule)}
            )

    return {
        "track": TRACK,
        "models": models,
        "primary_models": [GPT, QWEN],
        "seeds": list(SEEDS),
        "train_ratio": TRAIN_RATIO,
        "ood_datasets": [],
        "source_model_records": len(records),
        "held_out_model_records": held_out_records,
        "seed_source_ids": seed_source_ids,
        "totals": _audit_counts(totals),
        "by_seed_dataset": cells,
        "exceptions": sorted(
            exceptions, key=lambda r: (r["seed"], r["dataset"], r["split"], r["index"])
        ),
        "excluded_training_variants": excluded,
    }


@contextmanager
def output_file(path: Path) -> Iterator[TextIO]:
    """Never overwrite another run or leave partial output on validation errors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("x", encoding="utf-8", newline="")
    try:
        with stream:
            yield stream
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def prepare(
    questions: Iterable[Query], output: Path, *, coverage_aware: bool = False
) -> None:
    with output_file(output) as stream:
        for source in questions:
            query = source.for_policy(coverage_aware=coverage_aware)
            request = {"prompt": query.prompt, "models": query.candidates}
            row = {**query.key._asdict(), "request": request}
            if coverage_aware:
                row["policy"] = COVERAGE_RECIPE
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_key(row: dict, number: int) -> Key:
    if not isinstance(row, dict):
        raise ValueError(f"Expected an object on line {number}")
    key = Key(*(row.get(name) for name in Key._fields))
    if (
        type(key.seed) is not int
        or key.seed not in SEEDS
        or type(key.index) is not int
        or key.index < 0
        or not isinstance(key.dataset, str)
        or not key.dataset
        or not isinstance(key.split, str)
        or not key.split
    ):
        raise ValueError(f"Invalid key on line {number}")
    return key


class _Receipt(NamedTuple):
    request_sha256: str
    bucket: tuple[str, ...]


def _selections(
    path: Path, config_hash: str, *, coverage_aware: bool, generic: bool
) -> dict[tuple[Key, str | None], _Receipt]:
    if generic and coverage_aware:
        raise ValueError("Generic exports cannot use the coverage policy")
    if not generic:
        validate_config_hash(config_hash)
    selections = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            key = read_key(row, number)
            model = row.get("selected_model")
            if not isinstance(model, str) or not model:
                raise ValueError(f"Unavailable model at {key}")
            decision = key.decision_key((model,))
            if decision in selections:
                raise ValueError(f"Duplicate selection at {key}")
            if not config_hash or row.get("config_hash") != config_hash:
                raise ValueError(f"Config hash mismatch at {key}")
            status = row.get("selection_status")
            if status not in ("selected", "fallback"):
                raise ValueError(f"No final selection at {key}")
            digest = row.get("request_sha256")
            if not isinstance(digest, str) or not digest:
                raise ValueError(
                    f"Missing request fingerprint at {key}. Capture fresh receipts."
                )
            if generic:
                if row.get("policy") != GENERIC_POLICY:
                    raise ValueError(f"Expected a generic policy receipt at {key}")
                bucket = (model, status)
            else:
                try:
                    bucket = frozen_choice(row, coverage_aware=coverage_aware)
                except ValueError as exc:
                    raise ValueError(f"{exc} at {key}") from exc
            selections[decision] = _Receipt(digest, bucket)
    return selections


def export(
    questions: Iterable[Query],
    results: Path,
    config_hash: str,
    output: Path,
    *,
    coverage_aware: bool = False,
    generic: bool = False,
) -> dict:
    """Join by original keys, independent of the order Preview results arrive."""
    choices = _selections(
        results, config_hash, coverage_aware=coverage_aware, generic=generic
    )
    counts = defaultdict(Counter)
    with output_file(output) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("seed", "dataset", "index", "model", "split"))
        for source in questions:
            query = source.for_policy(coverage_aware=coverage_aware)
            key = query.key
            candidates = query.candidates
            decision = key.decision_key(candidates)
            if decision not in choices:
                raise ValueError(
                    f"Missing selection at {key} for candidates {candidates}"
                )
            digest, bucket = choices.pop(decision)
            model = bucket[0]
            if model not in candidates:
                raise ValueError(f"Unavailable model at {key}")
            if coverage_aware and bucket[2] != eligibility(candidates):
                raise ValueError(f"Eligibility mismatch at {key}")
            if digest != query.request_sha256():
                raise ValueError(f"Request fingerprint mismatch at {key}")
            writer.writerow((key.seed, key.dataset, key.index, model, key.split))
            counts[key.seed, key.dataset][bucket] += 1
        if choices:
            key, _ = next(iter(choices))
            raise ValueError(f"Unexpected selection at {key}")
    return counts


def positive_count(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Expected a positive question count")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "audit", help="Check binary and coverage-aware eligibility without inference"
    )
    plan = commands.add_parser("prepare", help="Write private routing requests")
    plan.add_argument(
        "--training-sample",
        type=positive_count,
        metavar="N",
        help="Use up to N training questions from seed 42 for a smoke check",
    )
    write = commands.add_parser(
        "export", help="Verify Preview results and write decisions.csv"
    )
    for command in (check, plan, write):
        command.add_argument(
            "--data", type=Path, required=True, help="Official results/bench directory"
        )
        command.add_argument("--output", type=Path, required=True)
    for command in (plan, write):
        population = command.add_mutually_exclusive_group()
        population.add_argument(
            "--models", nargs="+", help="Declared subset of track model IDs"
        )
        population.add_argument(
            "--coverage-aware",
            action="store_true",
            help="Use the GPT-5/Qwen pair with a Claude-only exception on the full track",
        )
    write.add_argument("--results", type=Path, required=True)
    write.add_argument("--config-hash", required=True)
    write.add_argument(
        "--generic",
        action="store_true",
        help="Only accept explicitly marked generic receipts from a separate selector",
    )
    args = parser.parse_args()
    if args.command == "export" and args.generic and args.coverage_aware:
        parser.error("--generic cannot be used with --coverage-aware")
    try:
        loader = load_track(args.data)
        if args.command == "audit":
            with output_file(args.output) as stream:
                report = audit(loader)
                json.dump(report, stream, indent=2)
                stream.write("\n")
            print(json.dumps(report["totals"]))
            return
        if args.command == "prepare":
            questions = queries(
                loader, args.models, training=bool(args.training_sample)
            )
            if args.training_sample:
                questions = islice(questions, args.training_sample)
            prepare(questions, args.output, coverage_aware=args.coverage_aware)
            return
        counts = export(
            queries(loader, args.models),
            args.results,
            args.config_hash,
            args.output,
            coverage_aware=args.coverage_aware,
            generic=args.generic,
        )
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(
        "seed dataset model selection_status",
        "eligibility count" if args.coverage_aware else "count",
    )
    for (seed, dataset), totals in sorted(counts.items()):
        for bucket, count in sorted(totals.items()):
            print(seed, dataset, *bucket, count)


if __name__ == "__main__":
    main()
