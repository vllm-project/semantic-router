"""Rows for policy_eval.py from two models' graded answers on the same benchmark items.

For a pair you run yourself, such as a small and a large local model on GSM8K,
MBPP or a set of chat prompts, each model answers every item once and a grader
records whether the answer was right. This joins the two models' outcomes per
item into the rows policy_eval.py reads.

Outcomes are JSONL, one file per model, one line per item:

  {"id": "gsm8k-0017", "ok": 1, "group": "gsm8k", "output_tokens": 212}

`ok` is the graded outcome in [0, 1]. `group` (optional) names the benchmark,
and `--group` keeps one of them. `output_tokens` is needed for `--cost tokens`
only. An id repeated within a file, an item missing from the other file, or a
group that differs between the files is an error.

A row is one item, with its id as both id and task. Each model answered once,
so within-task AUROC is undefined; keep one benchmark per rows file (`--group`)
so that the report's numbers are within one benchmark and not a score that
only tells benchmarks apart.

Costs, since local models have no price:
  share   the small model 0 and the large one 1 (default). A budget per task is
          then the share of items the large model answers, and the static mix
          is a random router at that share.
  tokens  output tokens x parameter count (--params SMALL,LARGE, in any unit),
          scaled so that the large model's mean cost per item is 1.

Usage: python prepare_model_pair.py --small small.jsonl --large large.jsonl --out rows.jsonl
           [--group NAME] [--cost share|tokens --params 4,14] [--names small,large]
"""

from __future__ import annotations

import argparse
import json

# A pair: the small and the large model.
PAIR = 2


def read_outcomes(path):
    """Map id to outcome record from a JSONL file, rejecting a repeated id or a bad `ok`."""
    out = {}
    with open(path) as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            if r["id"] in out:
                raise ValueError(f"{path}:{n}: duplicate id {r['id']!r}")
            if not 0.0 <= float(r["ok"]) <= 1.0:
                raise ValueError(f"{path}:{n}: ok {r['ok']!r} is outside [0, 1]")
            out[r["id"]] = r
    return out


def build_rows(
    small, large, names=("small", "large"), group=None, cost="share", params=None
):
    """One row per item that both models answered, as policy_eval.py reads rows."""
    for sid, lid in ((small, large), (large, small)):
        missing = sorted(set(sid) - set(lid))
        if missing:
            raise ValueError(f"item {missing[0]!r} is graded for one model only")
    ids = []
    for i in sorted(small):
        g = small[i].get("group")
        if g != large[i].get("group"):
            raise ValueError(
                f"item {i!r}: group {g!r} and {large[i].get('group')!r} differ"
            )
        if group is None or g == group:
            ids.append(i)
    if not ids:
        raise ValueError(f"no items in group {group!r}")
    groups = sorted({str(small[i].get("group")) for i in ids})
    if len(groups) > 1:
        raise ValueError(
            f"items come from several groups {groups}; choose one with --group"
        )
    if cost == "share":
        costs = dict.fromkeys(ids, (0.0, 1.0))
    elif cost == "tokens":
        if not params or len(params) != PAIR:
            raise ValueError("--cost tokens needs --params SMALL,LARGE")
        for i in ids:
            for r in (small[i], large[i]):
                if r.get("output_tokens") is None:
                    raise ValueError(f"item {i!r}: no output_tokens for --cost tokens")
        scale = sum(large[i]["output_tokens"] * params[1] for i in ids) / len(ids)
        if scale <= 0:
            raise ValueError("the large model produced no output tokens")
        costs = {
            i: (
                small[i]["output_tokens"] * params[0] / scale,
                large[i]["output_tokens"] * params[1] / scale,
            )
            for i in ids
        }
    else:
        raise ValueError(f"unknown cost {cost!r}")
    return [
        {
            "id": i,
            "task": i,
            "attempts": {
                names[0]: {"ok": float(small[i]["ok"]), "cost": round(costs[i][0], 6)},
                names[1]: {"ok": float(large[i]["ok"]), "cost": round(costs[i][1], 6)},
            },
        }
        for i in ids
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--small", required=True, help="the small model's outcomes (JSONL)")
    ap.add_argument("--large", required=True, help="the large model's outcomes (JSONL)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", help="keep the items of this group only")
    ap.add_argument("--cost", choices=("share", "tokens"), default="share")
    ap.add_argument("--params", help="SMALL,LARGE parameter counts, for --cost tokens")
    ap.add_argument(
        "--names", default="small,large", help="attempt names for --cheap and --strong"
    )
    a = ap.parse_args(argv)
    names = tuple(a.names.split(","))
    if len(names) != PAIR or names[0] == names[1]:
        ap.error("--names takes two different names")
    params = [float(p) for p in a.params.split(",")] if a.params else None
    rows = build_rows(
        read_outcomes(a.small), read_outcomes(a.large), names, a.group, a.cost, params
    )
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
