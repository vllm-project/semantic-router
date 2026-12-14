"""A known-good cost-saver plugin used as the agent few-shot seed.

Admission still has to pass: this only teaches the writer the shape of a
working proposer. The host scores every draft on held-out replay.
"""

SEED_PROPOSER = '''
import copy

def propose(request: dict) -> list[dict]:
    doc = copy.deepcopy(request["document"])
    stats = request.get("stats") or {}
    # cost_order: cheapest first when the host provides it
    order = list(stats.get("cost_order") or [])
    changed = []
    for recipe in doc.get("recipes") or []:
        for dec in recipe.get("decisions") or []:
            refs = dec.get("modelRefs") or []
            if not refs:
                continue
            names = [r.get("model") for r in refs if r.get("model")]
            if not names:
                continue
            # Prefer the cheapest inventory model that is not already first.
            if order:
                cheap = [m for m in order if m not in (stats.get("never_route") or [])]
                if cheap and names[0] != cheap[0]:
                    dec["modelRefs"] = [{"model": cheap[0]}] + [
                        {"model": m} for m in names if m != cheap[0]
                    ]
                    changed.append(dec.get("name") or "?")
            elif len(names) > 1:
                dec["modelRefs"] = list(reversed([{"model": m} for m in names]))
                changed.append(dec.get("name") or "?")
            # Nudge a confidence gate when present.
            for cond in ((dec.get("rules") or {}).get("conditions") or []):
                pred = cond.get("predicate") or {}
                if "gte" in pred and isinstance(pred["gte"], (int, float)):
                    pred["gte"] = max(0.1, min(0.95, float(pred["gte"]) - 0.02))
                    cond["predicate"] = pred
                    changed.append("thr:" + str(cond.get("name") or cond.get("type")))
    if not changed:
        return []
    return [{"document": doc, "summary": "prefer cheaper modelRefs / softer gates: " + ",".join(changed[:8])}]
'''.lstrip()
