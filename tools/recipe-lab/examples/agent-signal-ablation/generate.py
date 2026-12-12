"""Generate paired SWE routing experiments from an existing recipe."""

import argparse
import copy
from pathlib import Path

import yaml

DIFFICULTY = "swe_difficulty"
PHASE = "swe_turn_type"
EFFORT = (
    "How much reasoning is needed to choose the very next action? Use the latest "
    "result and the remaining uncertainty. Judge this step even if the overall "
    "issue is difficult. Count repeated setup or test commands only once."
)
LEVELS = {
    "light": "The next command, lookup, check or edit is already determined.",
    "moderate": "One local inference is needed, such as tracing a known error to one function.",
    "deep": "Competing explanations or interacting constraints require comparing hypotheses, "
    "designing a discriminating test, or reasoning across components.",
}
ACTION = (
    "Which action should happen immediately after the latest observation? "
    "Use the current progress, including any earlier edits. The final deliverable "
    "may be a patch even when the next action is inspection or testing."
)
ACTIONS = {
    "mechanical": "Gather information, set up dependencies, run a known check, or report results.",
    "analysis": "Interpret conflicting evidence, diagnose an unresolved failure, or choose a design.",
    "implement": "A specific change is clear and the next action is to write or revise it.",
}


def named(items, name):
    matches = [item for item in items if item.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name}")
    return matches[0]


def signal(recipe, name):
    return named(recipe["signals"]["systemone"], name)


def difficulty_condition(recipe):
    hard = named(recipe["decisions"], "swe_hard_strong")["rules"]
    return named(hard["conditions"], DIFFICULTY)


def deep_condition(recipe):
    condition = difficulty_condition(recipe)
    if condition != {"type": "systemone", "name": DIFFICULTY, "label": "deep"}:
        raise ValueError("Expected the plain swe_difficulty:deep condition")
    return condition


def rewrite(rule, instructions, descriptions):
    question = rule["question"]
    choices = question.get("choices", [])
    if question["type"] != "choice" or sorted(c["key"] for c in choices) != sorted(
        descriptions
    ):
        raise ValueError(f"Unexpected choices for {rule['name']}")
    question["instructions"] = instructions
    for choice in choices:
        choice["description"] = descriptions[choice["key"]]


def use_band(recipe, threshold, *, ordinal=False):
    projections = recipe.setdefault("projections", {})
    score = "swe_expected_effort" if ordinal else "swe_deep_probability"
    source = {
        "type": "systemone",
        "name": DIFFICULTY if ordinal else DIFFICULTY + ":deep",
        "value_source": "raw",
        "weight": 1,
    }
    used = {
        item["name"]
        for group in ("scores", "mappings")
        for item in projections.get(group, [])
    }
    used.update(
        output["name"]
        for mapping in projections.get("mappings", [])
        for output in mapping["outputs"]
    )
    if used.intersection({score, "swe_deep_band", "swe_below_deep", "swe_above_deep"}):
        raise ValueError("The recipe already uses an experiment projection name")
    projections.setdefault("scores", []).append(
        {"name": score, "method": "weighted_sum", "inputs": [source]}
    )
    projections.setdefault("mappings", []).append(
        {
            "name": "swe_deep_band",
            "source": score,
            "method": "threshold_bands",
            "outputs": [
                {"name": "swe_below_deep", "lt": threshold},
                {"name": "swe_above_deep", "gte": threshold},
            ],
        }
    )
    condition = difficulty_condition(recipe) if ordinal else deep_condition(recipe)
    condition.clear()
    condition.update(type="projection", name="swe_above_deep")


def use_score(recipe, cutoff):
    condition = deep_condition(recipe)
    rule = signal(recipe, DIFFICULTY)
    rule["description"] = "Expected reasoning level for the next action."
    rule["question"] = {
        "type": "score",
        "instructions": EFFORT,
        "levels": list(LEVELS.values()),
    }
    rule["predicate"] = {"gte": cutoff}
    rule.pop("labels", None)
    del condition["label"]


def add_stall_rule(recipe):
    name = "swe_tool_stalled"
    rules = named(recipe["decisions"], "swe_hard_strong")["rules"]
    if rules.get("operator") != "OR":
        raise ValueError("Stall escalation requires the strong OR decision")
    metadata = recipe["signals"].setdefault("metadata", [])
    if any(item["name"] == name for item in metadata):
        raise ValueError("The recipe already declares the stall signal")
    metadata.append({"name": name, "key": name, "predicate": {"equals": "true"}})
    rules["conditions"].append({"type": "metadata", "name": name})


def variants(
    parent,
    recipe_name,
    threshold,
    mini_artifact=None,
    score_cut=1.5,
    *,
    score_on_parent=False,
    stall=False,
):
    if not 0 < threshold < 1 or not 0 <= score_cut <= len(LEVELS) - 1:
        raise ValueError("Use a probability in (0, 1) and an expected level in [0, 2]")
    arms = {"baseline": copy.deepcopy(parent)}

    def fork(name, source="baseline"):
        arms[name] = copy.deepcopy(arms[source])
        return named(arms[name]["recipes"], recipe_name)

    rewrite(signal(fork("difficulty"), DIFFICULTY), EFFORT, LEVELS)
    rewrite(signal(fork("phase"), PHASE), ACTION, ACTIONS)
    use_band(fork("deep_band"), threshold)
    use_band(fork("revised_deep_band", "difficulty"), threshold)
    if stall:
        add_stall_rule(fork("stall"))

    # Reading previous_turns requires the current user text. Capture that effect separately.
    control = fork("request_control")
    for name in (DIFFICULTY, PHASE):
        inputs = signal(control, name).setdefault("input", {})
        inputs["request"] = True
        inputs.pop("previous_turns", None)
    recent = fork("previous_turns", "request_control")
    for name in (DIFFICULTY, PHASE):
        signal(recent, name)["input"]["previous_turns"] = 2

    if mini_artifact and score_on_parent:
        raise ValueError(
            "Choose a managed Mini artifact or the parent's score deployment"
        )
    if mini_artifact:
        recipe = fork("mini_choice", "difficulty")
        catalog = arms["mini_choice"]["global"]["model_catalog"]
        deployment = catalog["system"]["decision_model"]["deployment"]
        target = catalog["deployments"][deployment]
        rule = signal(recipe, DIFFICULTY)
        if (
            rule.get("deployment", deployment) != deployment
            or target.get("provider") != "model_runtime"
            or target.get("endpoint")
            or target.get("replicas")
        ):
            raise ValueError(
                "Mini comparison requires difficulty on the managed default deployment"
            )
        target["artifact"] = mini_artifact
        use_score(fork("mini_score", "mini_choice"), score_cut)
    if mini_artifact or score_on_parent:
        if mini_artifact:
            use_band(fork("mini_choice_band", "mini_choice"), threshold)
        scored = fork("score_band", "mini_choice" if mini_artifact else "difficulty")
        use_score(scored, score_cut)
        use_band(scored, score_cut, ordinal=True)
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path, help="A new private directory")
    parser.add_argument("--recipe", default="default")
    parser.add_argument("--deep-cut", type=float, required=True)
    parser.add_argument(
        "--mini-artifact",
        help="Managed, score-capable model artifact, e.g. vllm-sr/vela3-mini",
    )
    parser.add_argument("--score-cut", type=float, default=1.5)
    parser.add_argument(
        "--score-on-parent",
        action="store_true",
        help="Generate a score band using the existing score-capable deployment",
    )
    parser.add_argument(
        "--stall",
        action="store_true",
        help="Add a separate arm reading swe_tool_stalled request metadata",
    )
    args = parser.parse_args()
    try:
        original = args.parent.read_bytes()
        parent = yaml.safe_load(original)
        arms = variants(
            parent,
            args.recipe,
            args.deep_cut,
            args.mini_artifact,
            args.score_cut,
            score_on_parent=args.score_on_parent,
            stall=args.stall,
        )
        args.output.mkdir(mode=0o700)
        for name, arm in arms.items():
            content = yaml.safe_dump(arm, sort_keys=False, allow_unicode=True)
            data = original if name == "baseline" else content.encode("utf-8")
            (args.output / (name + ".yaml")).write_bytes(data)
    except (KeyError, ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
