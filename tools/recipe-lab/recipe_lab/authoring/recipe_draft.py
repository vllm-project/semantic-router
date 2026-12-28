"""Create a dataset-free draft of a routing recipe bound to your own models.

Each model group of the recipe (its levels and pools, e.g. fast, strong,
vision) is bound to models of your v0.5 provider config with
``--bind GROUP=MODEL[,MODEL...]``. The recipes' composer writes the config,
your provider config keeps its listeners and endpoints, and both
``vllm-sr config validate --offline`` and the native Router must accept it
before the draft package is written.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

from recipe_lab.authoring.recipe_template import (
    compose_bound,
    into_provider_config,
    render,
    template_info,
)

DRAFT_SCHEMA = "recipe-lab-recipe-draft-v1"


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_binds(values):
    """``GROUP=MODEL[,MODEL...]`` options as each group's models, in order."""
    bindings = {}
    for value in values or ():
        group, sep, models = value.partition("=")
        names = [name.strip() for name in models.split(",") if name.strip()]
        if not sep or not group.strip() or not names:
            raise ValueError(f"--bind must be GROUP=MODEL[,MODEL...], got {value!r}")
        if group.strip() in bindings:
            raise ValueError(f"--bind names group {group.strip()!r} twice")
        bindings[group.strip()] = names
    return bindings


def _capabilities(card):
    caps = card.get("capabilities")
    if not isinstance(caps, list) or not all(isinstance(c, str) for c in caps):
        raise ValueError(
            f"{card['name']}: declare capabilities on the actual provider model"
        )
    return {c.strip().lower() for c in caps}


def validate_cards(providers_doc, template, bindings):
    """Every group bound, to models of the provider config that can serve it."""
    if not isinstance(providers_doc, dict) or providers_doc.get("version") != "v0.5":
        raise ValueError(
            "requires a v0.5 provider configuration; migrate old inputs explicitly"
        )
    groups = template["groups"]
    unknown = sorted(set(bindings) - set(groups))
    if unknown:
        raise ValueError(
            f"{template['recipe']} has no group {', '.join(unknown)}; its groups: "
            + ", ".join(sorted(groups))
        )
    missing = sorted(set(groups) - set(bindings))
    if missing:
        raise ValueError(
            "bind every group of "
            + template["recipe"]
            + ": "
            + "; ".join(
                f"{name} (the style recommends {', '.join(groups[name]['recommended']) or 'nothing'})"
                for name in missing
            )
        )
    models = (providers_doc.get("providers") or {}).get("models") or []
    cards = {card.get("name"): card for card in models if isinstance(card, dict)}
    if len(cards) != len(models) or not all(cards):
        raise ValueError("expected uniquely named provider cards")
    for group, names in bindings.items():
        if not isinstance(names, list) or not names or len(set(names)) != len(names):
            raise ValueError(f"{group}: expected a non-empty list of distinct models")
        requirement = groups[group]["requirement"]
        for name in names:
            card = cards.get(name)
            if card is None:
                raise ValueError(f"{name}: not a providers.models entry")
            backends = card.get("backend_refs")
            if (
                not isinstance(backends, list)
                or not backends
                or not all(isinstance(ref, dict) for ref in backends)
            ):
                raise ValueError(f"{name}: configure a real backend_refs entry")
            caps = _capabilities(card)
            if caps.isdisjoint({"text", "chat"}):
                raise ValueError(f"{name}: text generation capability is required")
            aliases = {
                "tools": {"tools", "tool_use"},
                "vision": {"vision", "image_input"},
            }
            for need in requirement["capabilities"]:
                if caps.isdisjoint(aliases.get(need, {need})):
                    raise ValueError(f"{name}: {group} needs {need}")
            window = card.get("context_window_size")
            for field in ("context_window_size", "max_output_tokens"):
                value = card.get(field)
                if type(value) is not int or value < 1:
                    raise ValueError(
                        f"{name}: declare a known positive {field} on providers.models"
                    )
            if (
                requirement["min_context_window"]
                and window < requirement["min_context_window"]
            ):
                raise ValueError(
                    f"{name}: {group} needs a context window of at least "
                    f"{requirement['min_context_window']} tokens, it declares {window}"
                )


def _tool(executable):
    resolved = shutil.which(str(executable))
    if not resolved:
        raise ValueError(f"required executable not found: {executable}")
    return Path(resolved).resolve()


def _run(argv):
    # Keep native diagnostics on stderr; do not write them into the shareable manifest.
    cmd = subprocess.run(
        [str(x) for x in argv], stdout=subprocess.PIPE, text=True, check=False
    )
    if cmd.returncode:
        raise ValueError(
            f"{Path(argv[0]).name} failed ({cmd.returncode}): {cmd.stdout.strip()}"
        )
    return cmd.stdout


def _dump(path, value):
    path.write_text(
        yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def generate(args):
    from recipe_lab.report.report_delivery import write_report  # noqa: PLC0415

    cli, router = _tool(args.vllm_sr), _tool(args.router)
    providers, out = args.providers.resolve(), args.out.resolve()
    if out.exists():
        raise ValueError(f"refusing to replace existing output: {out}")
    provider_hash = _hash(providers)
    providers_doc = yaml.safe_load(providers.read_bytes())
    template = template_info(
        recipe=args.recipe, style=args.style, root=args.recipes_root
    )
    bindings = parse_binds(args.bind)
    validate_cards(providers_doc, template, bindings)
    composed = compose_bound(
        template,
        bindings,
        providers_doc["providers"]["models"],
        platform=args.platform,
    )
    result = into_provider_config(providers_doc, composed, args.public_model)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".recipe-draft-") as tmp:
        package = Path(tmp) / "package"
        package.mkdir(mode=0o700)
        _dump(package / "bindings.yaml", bindings)
        config = package / "config.yaml"
        config.write_text(render(template, result), encoding="utf-8")
        _run([cli, "config", "validate", "--offline", "--config", config])
        checked = json.loads(
            _run(
                [
                    router,
                    "-validate-config",
                    "-config",
                    config,
                    "-gateway",
                    "standalone",
                ]
            )
        )
        if checked.get("valid") is not True:
            raise ValueError("native Router did not report valid=true")
        if _hash(providers) != provider_hash:
            raise ValueError("the provider config changed while the draft was written")
        manifest = {
            "schema": DRAFT_SCHEMA,
            "config_version": "v0.5",
            "status": "statically_validated",
            "gateway_started": False,
            "business_quality_measured": False,
            "public_model": args.public_model,
            "bindings": bindings,
            "search_options": {
                "source": {
                    "bindings": bindings,
                    "template": {
                        k: template[k] for k in ("recipe", "style", "version", "sha256")
                    },
                    "platform": args.platform,
                }
            },
            "template": {
                key: template[key] for key in ("recipe", "style", "version", "sha256")
            },
            "platform": args.platform,
            "toolchain": {
                "cli_version": _run([cli, "--version"]).strip(),
                "cli_launcher_sha256": _hash(cli),
                "router_sha256": _hash(router),
                "generator_sha256": _hash(Path(__file__)),
            },
            "sha256": {
                "providers": provider_hash,
                "bindings.yaml": _hash(package / "bindings.yaml"),
                "config.yaml": _hash(config),
            },
            "changes": [
                "Each group takes the models you bound, in the order you gave; a "
                "decision starts at its group's first model and fails over in that order.",
                "The listeners, models and endpoints are your provider config's. The "
                "recipe, its entrypoints and its decision model are the recipes' composer's.",
            ],
            "router_warning_count": len(checked.get("warnings") or []),
        }
        (package / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        write_report(package / "report.md", [manifest])
        if out.exists():
            raise ValueError(f"output appeared during generation: {out}")
        package.rename(out)
    return manifest


def main(argv=None, *, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--providers", type=Path, required=True)
    p.add_argument(
        "--recipe", required=True, help="routing recipe id, e.g. software-engineering"
    )
    p.add_argument("--style", help="recommendation style (default: the recipe's)")
    p.add_argument(
        "--bind",
        action="append",
        required=True,
        help="GROUP=MODEL[,MODEL...]: a level or pool of the recipe and the "
        "provider models it takes, in order (repeatable; every group is bound)",
    )
    p.add_argument("--public-model", default="vllm-sr/recipe-lab")
    p.add_argument(
        "--platform",
        choices=("cpu", "amd", "nvidia"),
        default="cpu",
        help="where the decision model runs: the recipe's CPU default, or its "
        "GPU default on amd or nvidia",
    )
    p.add_argument(
        "--recipes-root",
        default=None,
        help="the recipes tree (default: the checkout's)",
    )
    p.add_argument("--vllm-sr", default="vllm-sr")
    p.add_argument(
        "--router", required=True, help="Native Router binary used by the deployment"
    )
    p.add_argument(
        "--out", required=True, type=Path, help="New private draft directory"
    )
    args = p.parse_args(argv)
    try:
        result = generate(args)
    except (
        OSError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        p.exit(2, f"recipe-draft: {exc}\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.out),
                "report": str((args.out / "report.md").resolve()),
            }
        )
    )


if __name__ == "__main__":
    main()
