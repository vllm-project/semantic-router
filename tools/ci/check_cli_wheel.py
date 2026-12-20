#!/usr/bin/env python3
"""Exercise agent bootstrap capabilities from an installed wheel, without Docker."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROUTING_RECIPE = "software-engineering"
DEFAULT_IMAGES = (
    "VLLM_SR_CONTAINER_IMAGE_DEFAULT",
    "VLLM_SR_CONTAINER_IMAGE_ROCM",
    "VLLM_SR_CONTAINER_IMAGE_CUDA",
    "VLLM_SR_DASHBOARD_CONTAINER_IMAGE_DEFAULT",
)


def check_wheel(wheel: Path, image_tag: str | None = None) -> None:
    wheel = wheel.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="vllm-sr-wheel-") as temporary:
        root = Path(temporary)
        environment = root / "venv"
        python = environment / (
            "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        )
        child_env: dict[str, str] | None = None
        launcher_version: str | None = None
        if sys.platform not in {"darwin", "linux"}:
            venv.EnvBuilder(with_pip=True).create(environment)
            subprocess.run(
                args=[
                    str(python),
                    "-I",
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    str(wheel),
                ],
                cwd=root,
                check=True,
            )
        else:
            child_env = {
                "PATH": os.defpath,
                "HOME": str(root),
                "TMPDIR": str(root),
                "SHELL": "/bin/bash",
                "PIP_CONFIG_FILE": os.devnull,
            }
            shell_config = root / ".bashrc"
            existing_shell_config = "export EXISTING_SETTING=preserved\n"
            shell_config.write_text(data=existing_shell_config, encoding="utf-8")
            subprocess.run(
                args=[
                    "bash",
                    str(Path(__file__).resolve().parents[2] / "install.sh"),
                    "--mode",
                    "cli",
                    "--runtime",
                    "skip",
                    "--no-launch",
                    "--python",
                    sys.executable,
                    "--pip-spec",
                    str(wheel),
                    "--install-root",
                    str(root),
                    "--bin-dir",
                    str(root / "bin"),
                ],
                cwd=root,
                env=child_env,
                check=True,
                timeout=300,
            )
            completion = shell_config.read_text(encoding="utf-8")
            if not completion.startswith(existing_shell_config) or (
                "vllm-sr completion show bash" not in completion
            ):
                raise RuntimeError(
                    "installer did not preserve and extend shell configuration"
                )
            if (root / "runtime.env").exists():
                raise RuntimeError(
                    "CLI-only installation configured a container runtime"
                )
            launcher_version = subprocess.check_output(
                args=[str(root / "bin" / "vllm-sr"), "--version"],
                cwd=root,
                env=child_env,
                text=True,
                timeout=60,
            ).strip()
            print(
                f"Installer launcher: {launcher_version}; completion stayed in isolated HOME."
            )

        def cli(*arguments: str) -> str:
            return cli_module("cli.main", *arguments)

        def cli_module(module: str, *arguments: str) -> str:
            # Neither the working directory nor PYTHONPATH can supply CLI code
            # or missing resources from the checkout under isolated Python.
            result = subprocess.run(
                args=[str(python), "-I", "-m", module, *arguments],
                cwd=root,
                env=child_env,
                text=True,
                capture_output=True,
                check=False,
                timeout=60,
            )
            if result.returncode:
                raise RuntimeError(
                    f"installed CLI failed: {' '.join(arguments) or module}\n"
                    f"{result.stdout}{result.stderr}"
                )
            return result.stdout

        version = cli("--version").strip()
        if launcher_version is not None and launcher_version != version:
            raise RuntimeError("installer launcher does not match the installed wheel")
        print(version)
        if image_tag is not None:
            images = subprocess.run(
                args=[
                    str(python),
                    "-I",
                    "-c",
                    "from cli import consts; print("
                    + ", ".join(f"consts.{name}" for name in DEFAULT_IMAGES)
                    + ")",
                ],
                cwd=root,
                env=child_env,
                text=True,
                capture_output=True,
                check=True,
                timeout=60,
            ).stdout.split()
            if len(images) != len(DEFAULT_IMAGES) or any(
                image.rsplit(":", 1)[-1] != image_tag for image in images
            ):
                raise RuntimeError(
                    f"installed CLI does not default to its {image_tag} images: {images}"
                )
            print(f"Installed wheel runs its own images: {', '.join(images)}")
        schema = json.loads(cli("config", "schema"))
        if not schema.get("sections"):
            raise RuntimeError("installed CLI has no progressive schema index")
        json.loads(cli("config", "schema", "--section", "providers.models"))
        serve_help = cli("serve", "--help")
        if "--replace-active-config" not in serve_help:
            raise RuntimeError("installed CLI cannot explicitly replace runtime config")
        for command in ("get", "plan", "apply", "validate"):
            cli("config", command, "--help")
        cli("route", "preview", "--help")
        probe_help = cli("route", "probe", "--help")
        for option in (
            "--expect-selected-model",
            "--expect-response-model",
            "--max-completion-tokens",
        ):
            if option not in probe_help:
                raise RuntimeError(f"installed route probe is missing {option}")
        config_path = root / "config.yaml"
        cli("config", "init", "--output", str(config_path))
        cli("config", "validate", "--config", str(config_path))
        catalog = json.loads(cli("recipe", "builtin", "list"))
        bundles = {item["name"]: item for item in catalog["bundles"]}
        engineering = bundles.get(ROUTING_RECIPE)
        if engineering is None or not any(
            recipe["decisions"] for recipe in engineering["recipes"]
        ):
            raise RuntimeError(f"installed CLI has no {ROUTING_RECIPE} routing recipe")
        bundle = root / ROUTING_RECIPE
        exported = json.loads(
            cli(
                "recipe",
                "builtin",
                "export",
                ROUTING_RECIPE,
                "--output-dir",
                str(bundle),
            )
        )
        if exported["sha256"] != engineering["sha256"] or set(engineering["files"]) != {
            path.name for path in bundle.iterdir() if path.is_file()
        }:
            raise RuntimeError(
                "installed wheel did not export its complete verified built-in bundle"
            )
        models = json.loads(cli_module("cli.model_catalog_export"))["models"]
        virtual = {model["id"] for model in models if model.get("kind") == "virtual"}
        if virtual != {f"vllm-sr/{name}" for name in bundles}:
            raise RuntimeError(
                f"installed catalog's virtual models are not its recipes: {sorted(virtual)}"
            )
        recipe_config = root / f"{ROUTING_RECIPE}.yaml"
        cli("recipe", "export", ROUTING_RECIPE, "--output", str(recipe_config))
        cli("config", "validate", "--config", str(recipe_config))
        print(
            "Installed wheel supports schema, config lifecycle, route evidence, the built-in routing recipes and recipe export."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument(
        "--image-tag", help="Tag every default first-party image must carry."
    )
    args = parser.parse_args()
    check_wheel(args.wheel, args.image_tag)


if __name__ == "__main__":
    main()
