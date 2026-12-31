"""Recipe IDs and links, as recipes.vllm-sr.ai writes them, resolved offline.

An ID names a routing recipe, `software-engineering`, and may carry a link's
query: `software-engineering?style=open-weights`. A link is the site's recipe
page, `https://recipes.vllm-sr.ai/r/<recipe>?<query>`. Only its path and query
are read, so the host is never contacted, and a preview of the site resolves
the same. An ID or link that names a renamed recipe or style by its previous id
resolves to it, with a note. The query picks what runs, never an endpoint or a
credential:

- `style`, the recommendation style: the model pack whose models the setup
  preselects and `recipe export` writes;
- `decision_model`, a decision model's slug or model id;
- `hardware`, a hardware id of the recipes' taxonomy, or `cpu`, which gives the
  platform the decision model runs on;
- `v`, the recipe's version the site was built with, which tells a link newer
  than this vllm-sr apart;
- `harness`, the site's own selection, which changes nothing here: one
  configuration serves every harness.

The recipes come from the `recipes/` tree, which a built CLI carries: RecipeCatalog
reads its files and composes a configuration with its one composer,
`recipes/tools/compose.py`.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import urllib.parse
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

from cli import __version__
from cli.retired_recipes import retired_name_message

SITE = "https://recipes.vllm-sr.ai"
UPGRADE = "Upgrade vllm-sr (pip install -U vllm-sr)"
# The query keys a link may carry, in the order the site writes them.
KEYS = ("style", "decision_model", "hardware", "v")
SITE_KEYS = ("harness",)
_ID = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?")
_VERSION = re.compile(r"\d+(?:\.\d+)*(?:[-+][0-9A-Za-z.-]+)?")
# serve's platform for each platform of the recipes' taxonomy, and back
SERVE_PLATFORMS = {"cpu": "cpu", "amd": "rocm", "nvidia": "cuda"}
TAXONOMY_PLATFORMS = {serve: own for own, serve in SERVE_PLATFORMS.items()}
# how far src/vllm-sr/cli/ sits below the repository root
REPOSITORY_DEPTH = 3


class RecipeError(ValueError):
    """A recipe, link or selection this vllm-sr cannot resolve, said for a terminal."""


class RecipeTooNewError(RecipeError):
    """A link made for a recipe this vllm-sr does not have yet."""


@dataclass(frozen=True)
class Selection:
    """What an ID or link selects; None takes the recipe's default."""

    recipe: str
    style: str | None = None
    decision_model: str | None = None
    hardware: str | None = None
    version: str | None = None
    link: bool = False

    @property
    def id(self) -> str:
        """The ID with the query it carries, in the site's order."""
        query = [
            (key, value)
            for key, value in (
                ("style", self.style),
                ("decision_model", self.decision_model),
                ("hardware", self.hardware),
                ("v", self.version),
            )
            if value
        ]
        if not query:
            return self.recipe
        return f"{self.recipe}?{urllib.parse.urlencode(query, safe='/')}"

    @property
    def url(self) -> str:
        """The site's page for this selection."""
        return f"{SITE}/r/{self.id}"


def parse(text: str) -> Selection:
    """An ID or a link, read without any catalog or network call."""
    text = text.strip()
    if not text:
        raise RecipeError(
            "no recipe given: pass an ID such as software-engineering, or a link"
        )
    link = text.startswith(("https://", "http://"))
    if link:
        parts = urllib.parse.urlsplit(text)
        match [segment for segment in parts.path.split("/") if segment]:
            case ["r", recipe]:
                query = parts.query
            case _:
                raise RecipeError(
                    f"{text} is not a recipe link: a link is {SITE}/r/<recipe>, with"
                    " its selection in the query"
                )
    else:
        recipe, _, query = text.partition("?")
    retired = retired_name_message(recipe)
    if retired:
        raise RecipeError(retired)
    if not _ID.fullmatch(recipe):
        raise RecipeError(f"{recipe!r} is not a recipe ID")
    values = _query(query, text)
    return Selection(
        recipe=recipe,
        style=values.get("style"),
        decision_model=values.get("decision_model"),
        hardware=values.get("hardware"),
        version=values.get("v"),
        link=link,
    )


def _query(query: str, text: str) -> dict[str, str]:
    try:
        pairs = urllib.parse.parse_qsl(
            query, keep_blank_values=True, strict_parsing=bool(query)
        )
    except ValueError as exc:
        raise RecipeError(f"cannot read the query of {text}: {exc}") from exc
    values: dict[str, str] = {}
    for key, value in pairs:
        if key.startswith("utm_") or key in SITE_KEYS:
            continue
        if key not in KEYS:
            raise RecipeTooNewError(
                f"{text} sets {key}, which this vllm-sr ({__version__}) does not read."
                f" {UPGRADE}."
            )
        if key in values:
            raise RecipeError(f"{text} sets {key} twice")
        pattern = {"decision_model": _MODEL, "v": _VERSION}.get(key, _ID)
        if not pattern.fullmatch(value):
            raise RecipeError(f"{text}: {value!r} is not a {key}")
        values[key] = value
    return values


def _version_key(version: str) -> tuple:
    """A semver-like version as numbers to compare; a pre-release sorts first."""
    core, _, suffix = version.partition("-")
    numbers = tuple(
        int(part) for part in core.split("+")[0].split(".") if part.isdigit()
    )
    return (*numbers, *(0,) * (3 - len(numbers)), 0 if suffix else 1)


@dataclass
class Resolved:
    """A selection made concrete: every choice filled in, and the configuration."""

    selection: Selection
    version: str
    config: dict[str, Any]
    # serve's platform (cpu, rocm or cuda); None leaves it to serve's own resolution
    platform: str | None
    decision_model: str
    style: str
    notes: list[str] = field(default_factory=list)

    @property
    def recipe(self) -> str:
        return self.selection.recipe

    @property
    def id(self) -> str:
        return self.selection.id

    def key_names(self) -> list[str]:
        """The variables the configuration's providers read their keys from:
        names only, which the configuration references and never holds."""
        names = []
        for model in (self.config.get("providers") or {}).get("models") or []:
            for ref in (
                model.get("backend_refs") or [] if isinstance(model, dict) else []
            ):
                auth = ref.get("auth") if isinstance(ref, dict) else None
                name = (auth or {}).get("api_key_env") or (ref or {}).get("api_key_env")
                if isinstance(name, str) and name not in names:
                    names.append(name)
        return names


def in_repository(module: Path, *parts: str) -> Path | None:
    """parts under the repository a CLI module sits in (src/vllm-sr/cli/), or None
    for a CLI installed where no repository is above it."""
    parents = module.resolve().parents
    if len(parents) <= REPOSITORY_DEPTH:
        return None
    return parents[REPOSITORY_DEPTH].joinpath(*parts)


class RecipeCatalog:
    """The routing recipes recipes-core's tree holds, read where this vllm-sr
    finds it: the tree a built CLI carries, else the repository's own."""

    PACKAGED = Path(__file__).resolve().parent / "recipe_assets" / "recipes"
    REPOSITORY = in_repository(Path(__file__), "recipes")

    def __init__(self, root: Path):
        self.root = root

    @classmethod
    def find(cls) -> RecipeCatalog:
        for root in (cls.PACKAGED, cls.REPOSITORY):
            if root is not None and (root / "routing").is_dir():
                return cls(root)
        raise RecipeError(
            f"this vllm-sr ({__version__}) carries no routing recipes: it was built"
            " without recipes/"
        )

    def _yaml(self, path: Path) -> dict[str, Any]:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise RecipeError(f"{path} does not hold a YAML object")
        return document

    @cached_property
    def recipes(self) -> dict[str, dict[str, Any]]:
        found = {}
        for path in sorted((self.root / "routing").glob("*/recipe.yaml")):
            found[path.parent.name] = self._yaml(path)
        return found

    @cached_property
    def renamed(self) -> dict[str, str]:
        """Each previous id of a renamed recipe, to the recipe's id now."""
        return {
            previous: recipe
            for recipe, header in self.recipes.items()
            for previous in header.get("previous_ids") or []
        }

    @cached_property
    def style_headers(self) -> dict[str, dict[str, Any]]:
        return {
            path.stem: self._yaml(path)
            for path in sorted((self.root / "packs").glob("*.yaml"))
        }

    @cached_property
    def styles(self) -> list[str]:
        return list(self.style_headers)

    @cached_property
    def renamed_styles(self) -> dict[str, str]:
        """Each previous id of a renamed style, to the style's id now."""
        return {
            previous: style
            for style, header in self.style_headers.items()
            for previous in header.get("previous_ids") or []
        }

    @cached_property
    def decision_models(self) -> dict[str, str]:
        """Each decision model's model id, by its slug and by the id itself."""
        found = {}
        for path in sorted((self.root / "decision-models").glob("*/*.yaml")):
            document = self._yaml(path)
            model_id = (document.get("model") or {}).get("model_id")
            slug = (document.get("meta") or {}).get("slug") or path.stem
            if isinstance(model_id, str):
                found[slug] = model_id
                found[model_id] = model_id
        return found

    @cached_property
    def hardware(self) -> dict[str, str]:
        """Each hardware id's platform (cpu, amd or nvidia), cpu included."""
        taxonomy = self._yaml(self.root / "taxonomy.yaml")
        found = {"cpu": "cpu"}
        for key, entry in (taxonomy.get("hardware") or {}).items():
            if isinstance(entry, dict) and entry.get("platform") in SERVE_PLATFORMS:
                found[str(key)] = entry["platform"]
        return found

    @cached_property
    def composer(self):
        """recipes/tools/compose.py, the recipes' one composer, as a module. It is
        registered under its name while it loads, as an import would be, since
        its dataclasses look their module up there."""
        path = self.root / "tools" / "compose.py"
        name = "vllm_sr_recipes_compose"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise RecipeError(f"this vllm-sr carries no recipe composer ({path})")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        return module

    def default_decision_model(self, recipe: str, platform: str | None) -> str:
        """The recipe's own decision model for a platform (cpu, amd or nvidia; None
        is cpu's), as the composer picks it."""
        try:
            return self.composer.default().default_decision_model(recipe, platform)
        except (KeyError, TypeError, ValueError) as exc:
            raise RecipeError(f"{recipe} names no default decision model") from exc

    def compose(
        self, recipe: str, style: str, decision_model: str, platform: str | None
    ) -> dict[str, Any]:
        """The recipe's configuration, as the recipes' own composer writes it."""
        try:
            config = self.composer.compose(
                recipe, style=style, decision_model=decision_model, platform=platform
            )
        except (ValueError, KeyError, OSError) as exc:
            raise RecipeError(f"composing {recipe} failed: {exc}") from exc
        if not isinstance(config, dict):
            raise RecipeError(f"composing {recipe} gave no configuration")
        return config

    def render(self, config: dict[str, Any]) -> str:
        """The configuration as YAML, written by the composer's own writer: no
        anchors, as the Router and recipe conformance expect, and byte for byte
        the site's file."""
        return self.composer.render(config)


def _newer(selection: Selection, what: str, have: list[str]) -> RecipeError:
    """A choice this vllm-sr lacks: from the site, a newer recipe needs a newer
    vllm-sr; typed, the list of what it has."""
    known = ", ".join(have) or "none"
    if selection.link or selection.version:
        return RecipeTooNewError(
            f"This vllm-sr ({__version__}) has no {what}, which the link names: it"
            f" has {known}. {UPGRADE}."
        )
    return RecipeError(
        f"This vllm-sr ({__version__}) has no {what}; it has {known}. A recipe newer"
        f" than this vllm-sr needs an upgrade (pip install -U vllm-sr)."
    )


def resolve(
    selection: Selection | str,
    *,
    catalog: RecipeCatalog | None = None,
    platform: str | None = None,
    decision_model: str | None = None,
    style: str | None = None,
    compose: bool = True,
) -> Resolved:
    """Every choice of a selection filled in, and the configuration it composes.

    The arguments win over the selection: platform is serve's (cpu, rocm or
    cuda), as `--platform` gives it, and decision_model and style are what a
    command's own options name. Without a platform from either, the composer
    leaves the decision model's device to the Router, the decision model is the
    recipe's CPU default, and Resolved.platform stays None so that serve
    resolves its own."""
    if isinstance(selection, str):
        selection = parse(selection)
    catalog = catalog or RecipeCatalog.find()
    notes = []
    current = catalog.renamed.get(selection.recipe)
    if current and selection.recipe not in catalog.recipes:
        title = catalog.recipes[current].get("title") or current
        notes.append(f"{selection.recipe} is now {current} ({title}); using {current}.")
        selection = replace(selection, recipe=current)
    header = catalog.recipes.get(selection.recipe)
    if header is None:
        raise _newer(selection, f"recipe {selection.recipe}", sorted(catalog.recipes))
    have = str(header.get("version") or "0")
    if selection.version:
        if _version_key(selection.version) > _version_key(have):
            raise RecipeTooNewError(
                f"{selection.recipe} {selection.version} (from the link) is newer than"
                f" this vllm-sr ({__version__}), which has {have}. {UPGRADE}, or start"
                f" the {have} it has with --recipe {selection.recipe}."
            )
        if selection.version != have:
            notes.append(
                f"{selection.recipe} {have}: this vllm-sr has a newer version than"
                f" the link's {selection.version}, and starts that."
            )
    packs = header.get("packs") or {}
    chosen_style = style or selection.style or packs.get("default")
    current = catalog.renamed_styles.get(chosen_style)
    if current and chosen_style not in catalog.styles:
        title = catalog.style_headers[current].get("title") or current
        notes.append(f"{chosen_style} is now {current} ({title}); using {current}.")
        chosen_style = current
    if chosen_style not in catalog.styles:
        raise _newer(selection, f"style {chosen_style}", catalog.styles)
    own = None
    if platform:
        own = TAXONOMY_PLATFORMS.get(platform)
        if own is None:
            raise RecipeError(
                f"--platform {platform}: use {', '.join(TAXONOMY_PLATFORMS)}"
            )
    elif selection.hardware:
        own = catalog.hardware.get(selection.hardware)
        if own is None:
            raise _newer(
                selection, f"hardware {selection.hardware}", sorted(catalog.hardware)
            )
    wanted = decision_model or selection.decision_model
    wanted = wanted or catalog.default_decision_model(selection.recipe, own)
    model_id = catalog.decision_models.get(str(wanted))
    if model_id is None:
        slugs = sorted(k for k in catalog.decision_models if "/" not in k)
        raise _newer(selection, f"decision model {wanted}", slugs)
    resolved_selection = replace(
        selection,
        style=chosen_style,
        decision_model=_slug(catalog, model_id),
        version=have,
    )
    config = (
        catalog.compose(selection.recipe, chosen_style, model_id, own)
        if compose
        else {}
    )
    return Resolved(
        selection=resolved_selection,
        version=have,
        config=config,
        platform=SERVE_PLATFORMS[own] if own else None,
        decision_model=model_id,
        style=chosen_style,
        notes=notes,
    )


def _slug(catalog: RecipeCatalog, model_id: str) -> str:
    return next(
        (
            k
            for k, v in catalog.decision_models.items()
            if v == model_id and "/" not in k
        ),
        model_id,
    )
