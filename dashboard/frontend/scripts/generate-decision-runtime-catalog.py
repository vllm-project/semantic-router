#!/usr/bin/env python3
"""Project canonical runtime registry metadata into the lightweight dashboard catalog.

No model-runtime dependencies are imported. Run with --check in validation to
reject a stale projection without requiring torch, a GPU, or the model cache.
"""

import argparse
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNTIME = ROOT / "src/model-runtime/vllm_srun"
EDITORIAL = ROOT / "tools/docs/supported_models.yaml"
OUTPUT = ROOT / "dashboard/frontend/src/pages/decisionRuntimeCatalog.generated.json"
BACKEND_OUTPUT = ROOT / "src/semantic-router/pkg/config/decision_catalog.generated.json"
RELEASE_OUTPUT = RUNTIME / "registry/releases.generated.json"


def release_literal(node, bindings):
    if isinstance(node, ast.Name):
        return release_literal(bindings[node.id], bindings)
    if isinstance(node, ast.JoinedStr):
        return "".join(
            (
                str(release_literal(part.value, bindings))
                if isinstance(part, ast.FormattedValue)
                else ast.literal_eval(part)
            )
            for part in node.values
        )
    return ast.literal_eval(node)


def registry_releases():
    """Every pinned release's literal facts, from literal identities and factory
    arguments, without importing runtime code."""
    organization = assignment(RUNTIME / "registry/tables/common.py", "ORG")
    releases = {}
    for path in sorted((RUNTIME / "registry/tables").glob("*.py")):
        if path.stem in {"__init__", "common"}:
            continue
        tree = ast.parse(path.read_text())
        factories = {
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        models = assignment(path, "MODELS")
        while isinstance(models, ast.Name):
            models = assignment(path, models.id)
        for model in models.elts:
            bindings = {"ORG": organization}
            constructor = model
            if model.func.id != "BuiltinModel":
                factory = factories[model.func.id]
                parameters = factory.args.args
                defaults = factory.args.defaults
                bindings.update(
                    (arg.arg, value)
                    for arg, value in zip(
                        parameters[len(parameters) - len(defaults) :],
                        defaults,
                        strict=True,
                    )
                )
                bindings.update(
                    (arg.arg, value)
                    for arg, value in zip(parameters, model.args, strict=False)
                )
                bindings.update((item.arg, item.value) for item in model.keywords)
                constructor = next(
                    node.value for node in factory.body if isinstance(node, ast.Return)
                )
            fields = {item.arg: item.value for item in constructor.keywords}
            repo = release_literal(fields["repo_id"], bindings)
            if repo in releases:
                raise ValueError(f"duplicate release: {repo}")
            releases[repo] = {
                field: release_literal(fields[source], bindings)
                for field, source in (
                    ("revision", "revision"),
                    ("family", "family"),
                    ("backbone", "backbone"),
                    ("minMemoryGiB", "min_device_memory_gib"),
                    ("parameters", "loaded_parameters"),
                )
            }
    return dict(sorted(releases.items()))


def release_projection():
    """The pinned revision of every release."""
    return {repo: facts["revision"] for repo, facts in registry_releases().items()}


def assignment(path, name):
    tree = ast.parse(path.read_text())
    return next(
        node.value
        for node in tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(target, ast.Name) and target.id == name
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
        )
    )


def descriptor_field(family, field):
    """The ``field`` node of a family's ``descriptor()``, or None."""
    family_tree = ast.parse((RUNTIME / f"families/{family}/family.py").read_text())
    descriptor = next(
        node
        for node in ast.walk(family_tree)
        if isinstance(node, ast.FunctionDef) and node.name == "descriptor"
    )
    return next(
        (
            value
            for node in ast.walk(descriptor)
            if isinstance(node, ast.Dict)
            for key, value in zip(node.keys, node.values, strict=True)
            if isinstance(key, ast.Constant) and key.value == field
        ),
        None,
    )


def descriptor_question_types(family):
    """The ``question_types`` node of a family's ``descriptor()``."""
    return descriptor_field(family, "question_types")


def descriptor_modalities(family):
    """The input modalities a family's decisions requests may carry: its
    descriptor's ``modalities``, else text only."""
    modalities = descriptor_field(family, "modalities")
    return ["text"] if modalities is None else list(ast.literal_eval(modalities))


def projection():
    """Read literal release entries and shared System One question kinds."""
    models = []
    organization = ast.literal_eval(
        assignment(RUNTIME / "registry/tables/common.py", "ORG")
    )
    kinds = ast.literal_eval(assignment(RUNTIME / "systemone.py", "QUESTION_TYPES"))
    # Fail closed if the families stop sharing these capabilities. Then the
    # projection must become family-specific before exposing deployment choices.
    decision1_kinds = assignment(RUNTIME / "families/decision1/questions.py", "KINDS")
    if (
        not isinstance(decision1_kinds, ast.Name)
        or decision1_kinds.id != "QUESTION_TYPES"
    ):
        raise ValueError("Decision 1.0 question kinds need an updated projection")
    for family, expected in (
        ("decision1", "KINDS"),
        ("decision2", None),
        ("decision3", None),
    ):
        capabilities = descriptor_question_types(family)
        if expected:
            if not (
                isinstance(capabilities, ast.Call)
                and len(capabilities.args) == 1
                and isinstance(capabilities.args[0], ast.Name)
                and capabilities.args[0].id == expected
            ):
                raise ValueError(f"{family} capabilities need an updated projection")
        elif tuple(ast.literal_eval(capabilities)) != tuple(kinds):
            raise ValueError(
                f"{family} capabilities no longer match shared System One kinds"
            )
    for family in ("decision2", "decision1", "decision3"):
        tree = ast.parse((RUNTIME / f"registry/tables/{family}.py").read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            if node.func.id != "BuiltinModel":
                continue
            fields = {field.arg: field.value for field in node.keywords}
            name = fields["repo_id"].values[-1].value.lstrip("/")
            models.append(
                {
                    "id": f"{organization}/{name}",
                    "name": name,
                    "provider": organization,
                    "family": ast.literal_eval(fields["family"]),
                    "revision": ast.literal_eval(fields["revision"]),
                    "backbone": ast.literal_eval(fields["backbone"]),
                    "minMemoryGiB": ast.literal_eval(fields["min_device_memory_gib"]),
                }
            )
    return {"questionTypes": kinds, "models": models}


def vela_entries(table):
    """The ``_vela(...)`` release entries of a Vela table's ``MODELS``."""
    entries = assignment(RUNTIME / f"registry/tables/{table}.py", "MODELS").elts
    for entry in entries:
        if (
            not isinstance(entry, ast.Call)
            or not isinstance(entry.func, ast.Name)
            or entry.func.id != "_vela"
        ):
            raise ValueError("Vela release entries require an updated task projection")
    return entries


def backend_projection(data):
    """The shared semantic task resolver consumes the same native facts, and
    the Router's load checks the input modalities each model reads and the
    span heads a model with span answers has."""
    models = [
        {
            "id": item["id"],
            "family": item["family"],
            "question_types": data["questionTypes"],
            "modalities": descriptor_modalities(item["family"]),
        }
        for item in data["models"]
    ]
    kinds_node = assignment(RUNTIME / "families/vela2/request.py", "QUESTION_TYPES")
    kinds = []
    for kind in kinds_node.elts:
        if (
            isinstance(kind, ast.Starred)
            and isinstance(kind.value, ast.Name)
            and kind.value.id == "SYSTEM_ONE_TYPES"
        ):
            kinds.extend(data["questionTypes"])
        elif (
            isinstance(kind, ast.Starred)
            and isinstance(kind.value, ast.Name)
            and kind.value.id == "LABELLED_TYPES"
        ):
            kinds.extend(
                ast.literal_eval(
                    assignment(RUNTIME / "families/vela2/request.py", "LABELLED_TYPES")
                )
            )
        else:
            kinds.append(ast.literal_eval(kind))
    organization = ast.literal_eval(
        assignment(RUNTIME / "registry/tables/common.py", "ORG")
    )
    # A Vela 2.0 release has the broad span head when its package ships the
    # head's file, and the router head always.
    broad_file = ast.literal_eval(
        assignment(RUNTIME / "families/vela2/package.py", "BROAD_HEAD_FILE")
    )
    for entry in vela_entries("vela2"):
        size = ast.literal_eval(entry.args[0])
        files = ast.literal_eval(entry.args[7])
        models.append(
            {
                "id": f"{organization}/Vela-2.0-{size}",
                "family": "vela2",
                "question_types": kinds,
                "modalities": descriptor_modalities("vela2"),
                "span_heads": (
                    ["router", "broad"] if broad_file in files else ["router"]
                ),
            }
        )
    vela3_heads = list(
        ast.literal_eval(assignment(RUNTIME / "families/vela3_shared.py", "SPAN_HEADS"))
    )
    vela3_kinds = list(
        ast.literal_eval(
            assignment(RUNTIME / "families/vela3/family.py", "QUESTION_TYPES")
        )
    )
    vision_model = RUNTIME / "families/vela3/vision_model.py"
    vela3_answers = {
        "ultrabert": {
            "question_types": vela3_kinds,
            "modalities": descriptor_modalities("vela3"),
            "span_heads": vela3_heads,
        },
        "ultravbert": {
            "question_types": list(
                ast.literal_eval(assignment(vision_model, "QUESTION_TYPES"))
            ),
            "modalities": list(
                ast.literal_eval(assignment(vision_model, "MODALITIES"))
            ),
        },
    }
    for entry in vela_entries("vela3"):
        backbone = ast.literal_eval(entry.args[4])
        if backbone not in vela3_answers:
            raise ValueError(
                f"the vela3 {backbone} backbone needs an updated task projection"
            )
        models.append(
            {
                "id": f"{organization}/{ast.literal_eval(entry.args[0])}",
                "family": "vela3",
                **vela3_answers[backbone],
            }
        )
    # The Vela 3.0 d3 sizes answer their base's System One kinds and span
    # questions, and read what their d3 base reads.
    d3_kinds = list(ast.literal_eval(descriptor_question_types("vela3_d3")))
    for entry in vela_entries("vela3_d3"):
        models.append(
            {
                "id": f"{organization}/{ast.literal_eval(entry.args[0])}",
                "family": "vela3_d3",
                "question_types": d3_kinds,
                "modalities": descriptor_modalities("decision3"),
                "span_heads": vela3_heads,
            }
        )
    # The Vela 3.1 picos answer the vela3 kinds on one network, text only.
    pico_kinds = list(
        ast.literal_eval(
            assignment(RUNTIME / "families/vela3_pico/family.py", "QUESTION_TYPES")
        )
    )
    for entry in vela_entries("vela3_pico"):
        models.append(
            {
                "id": f"{organization}/{ast.literal_eval(entry.args[0])}",
                "family": "vela3_pico",
                "question_types": pico_kinds,
                "modalities": descriptor_modalities("vela3_pico"),
                "span_heads": vela3_heads,
            }
        )
    # The MOBIUS-1 packages answer their family's System One types about what
    # it reads. Its extension types are asked on the System One API, never by a
    # rule, and its span package has no router or broad head.
    mobius_kinds = list(ast.literal_eval(descriptor_question_types("mobius")))
    for repo, facts in registry_releases().items():
        if facts["family"] == "mobius":
            models.append(
                {
                    "id": repo,
                    "family": "mobius",
                    "question_types": mobius_kinds,
                    "modalities": descriptor_modalities("mobius"),
                }
            )
    return {"models": models}


# The Supported models YAML indents a family or model by two spaces and its
# fields by four.
EDITORIAL_ENTRY_INDENT = 2
EDITORIAL_FIELD_INDENT = 4
# The only fields the projection reads; every other field is left to the docs
# generator, which loads the file with PyYAML.
EDITORIAL_FIELDS = {"label", "family_label", "summary"}


def editorial_scalar(where, head, body):
    """The value of one editorial field: the text after its key and the more
    indented lines that follow it, read as YAML reads a scalar. Plain, single-
    and double-quoted scalars may run over several lines, which fold into one
    with single spaces, and so may folded (>, >-) blocks. A style this cannot
    read stops the run instead of yielding a cut-off summary."""
    if head[:1] in "|>":
        if head not in {">", ">-"}:
            raise ValueError(f"{where}: use a plain, quoted or folded (>-) scalar")
        return " ".join(body)
    text = " ".join(([head] if head else []) + body)
    if head[:1] == "'":
        value, at = [], 1
        while at < len(text):
            if text[at] != "'":
                value.append(text[at])
            elif text[at + 1 : at + 2] == "'":
                value.append("'")
                at += 1
            else:
                if text[at + 1 :].strip():
                    raise ValueError(f"{where}: text after the closing quote")
                return "".join(value)
            at += 1
        raise ValueError(f"{where}: a single-quoted scalar is never closed")
    if head[:1] == '"':
        at = 1
        while at < len(text) and text[at] != '"':
            at += 2 if text[at] == "\\" else 1
        if at >= len(text) or text[at + 1 :].strip():
            raise ValueError(f"{where}: a double-quoted scalar is not closed once")
        try:
            return json.loads(text[: at + 1])
        except ValueError as error:
            raise ValueError(f"{where}: unreadable double-quoted scalar") from error
    if head[:1] in "[{&*!%@`":
        raise ValueError(f"{where}: use a plain, quoted or folded (>-) scalar")
    return text


def editorial():
    """The family labels and model summaries of the Supported models pages
    (tools/docs/supported_models.yaml). Read without a YAML library: its
    two-level block mappings hold scalars in any of YAML's styles, and the
    fields the projection does not read are skipped."""
    sections = {"families": {}, "models": {}}
    section = entry = None
    lines = EDITORIAL.read_text().splitlines()
    at = 0
    while at < len(lines):
        line = lines[at]
        at += 1
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0:
            section = sections.get(text.removesuffix(":"))
            entry = None
        elif section is None:
            continue
        elif indent == EDITORIAL_ENTRY_INDENT:
            entry = section.setdefault(text.removesuffix(":"), {})
        elif (
            indent == EDITORIAL_FIELD_INDENT
            and entry is not None
            and not text.startswith("- ")
        ):
            key, _, head = text.partition(":")
            if key not in EDITORIAL_FIELDS:
                continue
            body = []
            while at < len(lines):
                following = lines[at]
                if following.strip() and (
                    len(following) - len(following.lstrip(" "))
                    <= EDITORIAL_FIELD_INDENT
                ):
                    break
                if following.strip() and not following.strip().startswith("#"):
                    body.append(following.strip())
                at += 1
            entry[key] = editorial_scalar(
                f"{EDITORIAL.name}: {key}", head.strip(), body
            )
    return sections["families"], sections["models"]


def dashboard_projection(data, backend):
    """Every release of a family the Router's decision catalog serves: what the
    catalog says it answers and reads (nothing for a release it leaves out),
    the registry's facts and the editorial text."""
    families, summaries = editorial()
    served = {model["id"]: model for model in backend["models"]}
    served_families = {model["family"] for model in backend["models"]}
    models = []
    for repo, facts in registry_releases().items():
        if facts["family"] not in served_families:
            continue
        answers = served.get(repo, {})
        editorial_entry = summaries.get(repo, {})
        organization, _, name = repo.partition("/")
        models.append(
            {
                "id": repo,
                "name": name,
                "provider": organization,
                "family": facts["family"],
                "familyLabel": editorial_entry.get("family_label")
                or families.get(facts["family"], {}).get("label", ""),
                "revision": facts.get("revision", ""),
                "backbone": facts["backbone"],
                "minMemoryGiB": facts["minMemoryGiB"],
                "parameters": facts["parameters"],
                "questionTypes": answers.get("question_types", []),
                "modalities": answers.get("modalities", []),
                "spanHeads": answers.get("span_heads", []),
                "summary": editorial_entry.get("summary", ""),
            }
        )
    models.sort(key=lambda model: model["id"])
    return {"questionTypes": data["questionTypes"], "models": models}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = projection()
    backend_data = backend_projection(data)
    content = json.dumps(dashboard_projection(data, backend_data), indent=2) + "\n"
    backend = json.dumps(backend_data, indent=2) + "\n"
    releases = json.dumps(release_projection(), indent=2) + "\n"
    if args.check:
        if (
            not OUTPUT.exists()
            or json.loads(OUTPUT.read_text()) != json.loads(content)
            or not BACKEND_OUTPUT.exists()
            or json.loads(BACKEND_OUTPUT.read_text()) != json.loads(backend)
            or not RELEASE_OUTPUT.exists()
            or json.loads(RELEASE_OUTPUT.read_text()) != json.loads(releases)
        ):
            raise SystemExit(
                "Decision runtime projection is stale; run dashboard/frontend/scripts/generate-decision-runtime-catalog.py"
            )
    else:
        OUTPUT.write_text(content)
        BACKEND_OUTPUT.write_text(backend)
        RELEASE_OUTPUT.write_text(releases)


if __name__ == "__main__":
    main()
