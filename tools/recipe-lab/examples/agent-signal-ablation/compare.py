"""Run a paired question and context comparison against a model runtime."""

import argparse
import json
import time
import urllib.request
from pathlib import Path

import yaml
from generate import DIFFICULTY, PHASE, named, signal


def comparisons(row, revised, *, compare_score=False):
    if compare_score:
        yield (
            "control",
            "paired_readouts",
            {
                "state": row["control"]["state"],
                "questions": revised,
            },
        )
        return
    for context in ("control", "assistant"):
        body = row[context]
        for wording in ("original", "revised"):
            questions = body["questions"] if wording == "original" else revised
            yield context, wording, {"state": body["state"], "questions": questions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recipe", default="default")
    parser.add_argument("--url", required=True, help="Runtime /v1/decisions URL")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--compare-score",
        action="store_true",
        help="Ask the paired Mini choice and score questions on each control input",
    )
    args = parser.parse_args()
    revised = {}
    questions = {"difficulty": DIFFICULTY, "phase": PHASE}
    if args.compare_score:
        questions = {"mini_choice": DIFFICULTY, "mini_score": DIFFICULTY}
    for arm, name in questions.items():
        config = yaml.safe_load((args.arms / f"{arm}.yaml").read_bytes())
        recipe = named(config["recipes"], args.recipe)
        revised[arm if args.compare_score else name] = signal(recipe, name)["question"]

    with (
        args.pairs.open(encoding="utf-8") as source,
        args.output.open("x", encoding="utf-8") as output,
    ):
        for row in map(json.loads, source):
            for context, wording, body in comparisons(
                row, revised, compare_score=args.compare_score
            ):
                request = urllib.request.Request(
                    args.url,
                    data=json.dumps(dict(body, model=args.model)).encode(),
                    headers={"Content-Type": "application/json"},
                )
                start = time.monotonic()
                with urllib.request.urlopen(request, timeout=180) as response:
                    result = json.load(response)
                answers = result["answers"]
                for name, question in body["questions"].items():
                    expected = question["type"]
                    if expected not in answers.get(name, {}):
                        raise ValueError(
                            f"Missing {expected} at step {row['step']} for {name}"
                        )
                record = {
                    "step": row["step"],
                    "model": result["model"],
                    "context": context,
                    "wording": wording,
                    "seconds": time.monotonic() - start,
                    "answers": answers,
                    "usage": result.get("usage"),
                }
                print(json.dumps(record), file=output, flush=True)


if __name__ == "__main__":
    main()
