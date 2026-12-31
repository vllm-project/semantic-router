"""Recipe, entrypoint, and global profile contract validation."""

from cli.config_contract import (
    CONDITION_TYPE_DOMAIN,
    iter_condition_leaves,
    iter_routing_profiles,
)
from cli.model_runtime_defaults import effective_model_deployments
from cli.models import DEFAULT_RECIPE_NAME, Entrypoint, UserConfig
from cli.validation_error import ValidationError
from cli.validator_decision_model import public_model_name


def validate_domain_references(config: UserConfig) -> list[ValidationError]:
    """
    Validate that all domain references in decisions exist.

    Args:
        config: User configuration

    Returns:
        list: List of validation errors
    """
    errors = []
    for profile_name, routing in iter_routing_profiles(config):
        domain_names = {domain.name for domain in routing.signals.domains or []}
        for decision in routing.decisions:
            for condition in iter_condition_leaves(decision.rules.conditions):
                if (
                    condition.type == CONDITION_TYPE_DOMAIN
                    and condition.name not in domain_names
                ):
                    errors.append(
                        ValidationError(
                            f"Decision '{decision.name}' in recipe '{profile_name}' "
                            "references unknown domain "
                            f"'{condition.name}'",
                            field=f"recipes.{profile_name}.decisions.{decision.name}.rules.conditions",
                        )
                    )

    return errors


def _recipe_name_contract(
    config: UserConfig,
) -> tuple[set[str], list[ValidationError]]:
    errors: list[ValidationError] = []
    recipe_names = set() if config.recipes else {DEFAULT_RECIPE_NAME}
    for recipe in config.recipes:
        if recipe.name == "@global":
            errors.append(
                ValidationError(
                    "Recipe name '@global' is reserved for shared model services",
                    field="recipes.@global",
                )
            )
        if recipe.name in recipe_names:
            errors.append(
                ValidationError(
                    f"Duplicate recipe name '{recipe.name}'",
                    field=f"recipes.{recipe.name}",
                    hint="Rename one recipe so every recipe has a unique name.",
                )
            )
        recipe_names.add(recipe.name)
    return recipe_names, errors + _default_entrypoint_contract(config)


def _default_entrypoint_contract(config: UserConfig) -> list[ValidationError]:
    """One recipe is the default; several need exactly one chat entrypoint
    marked default: true."""
    errors: list[ValidationError] = []
    marked = [index for index, entry in enumerate(config.entrypoints) if entry.default]
    for index in marked:
        if config.entrypoints[index].api not in (None, "chat"):
            errors.append(
                ValidationError(
                    "only a chat entrypoint can be the default",
                    field=f"entrypoints[{index}].default",
                )
            )
    if len(marked) > 1:
        errors.append(
            ValidationError(
                f"entrypoints[{marked[0]}] is already the default; mark exactly one "
                "entrypoint default",
                field=f"entrypoints[{marked[1]}].default",
            )
        )
    recipes = len(config.recipes)
    if not recipes and config.entrypoints:
        errors.append(
            ValidationError(
                "no recipe is declared for them to map", field="entrypoints"
            )
        )
    elif recipes > 1 and not config.entrypoints:
        errors.append(
            ValidationError(
                f"{recipes} recipes need entrypoints, exactly one of them marked "
                "default: true",
                field="entrypoints",
            )
        )
    elif recipes > 1 and not marked:
        errors.append(
            ValidationError(
                f"{recipes} recipes need exactly one entrypoint marked default: true",
                field="entrypoints",
            )
        )
    return errors


def _normalized_string_list(
    value, field: str
) -> tuple[list[str], list[ValidationError]]:
    if value is None:
        return [], []
    if not isinstance(value, list):
        return [], [
            ValidationError(
                f"{field} must be a list of strings or null",
                field=field,
            )
        ]
    errors = []
    if any(not isinstance(item, str) for item in value):
        errors.append(
            ValidationError(
                f"{field} must contain only strings",
                field=field,
            )
        )
    return [
        item.strip() for item in value if isinstance(item, str) and item.strip()
    ], errors


def effective_entrypoints(config: UserConfig):
    """Source mappings plus the built-in vllm-sr/auto entrypoint of the default
    recipe when no chat entrypoint maps it."""
    entries = list(config.entrypoints)
    default = config.default_recipe.name
    if not any(
        default in entry.target_recipes and entry.api != "systemone"
        for entry in entries
    ):
        entries.insert(
            0, Entrypoint(model_names=["vllm-sr/auto"], recipe=default, default=True)
        )
    return entries


def _reserved_routing_models(
    config: UserConfig,
    api: str = "chat",
) -> tuple[set[str], list[ValidationError]]:
    models = [
        model
        for model in config.providers.models
        if (model.api_format == "systemone") == (api == "systemone")
    ]
    names = {model.name for model in models}
    if api == "systemone":
        names.update(
            public_model_name(value)
            for value in effective_model_deployments(config).values()
        )
        return {name for name in names if name}, []
    for model in models:
        if model.provider_model_id:
            names.add(model.provider_model_id)
        names.update((model.external_model_ids or {}).values())
    for model in models:
        names.update(adapter.name for adapter in (model.loras or []))
    return {name for name in names if isinstance(name, str) and name}, []


def _validate_entrypoints(
    config: UserConfig,
    recipe_names: set[str],
    reserved_models: dict[str, set[str]],
) -> list[ValidationError]:
    errors: list[ValidationError] = []
    claimed_models: set[tuple[str, str]] = set()
    for index, entrypoint in enumerate(effective_entrypoints(config)):
        if entrypoint.targets:
            for target_idx, target in enumerate(entrypoint.targets):
                if target.recipe not in recipe_names:
                    errors.append(
                        ValidationError(
                            f"Entrypoint target references unknown recipe '{target.recipe}'",
                            field=f"entrypoints.{index}.targets.{target_idx}.recipe",
                            hint=(
                                "Change this to the name of a recipe defined under recipes."
                            ),
                        )
                    )
        elif entrypoint.recipe not in recipe_names:
            errors.append(
                ValidationError(
                    f"Entrypoint references unknown recipe '{entrypoint.recipe}'",
                    field=f"entrypoints.{index}.recipe",
                    hint=("Change this to the name of a recipe defined under recipes."),
                )
            )
        api = entrypoint.api or "chat"
        for model_name in entrypoint.model_names:
            identity = (api, model_name)
            if identity in claimed_models:
                errors.append(
                    ValidationError(
                        f"Entrypoint model '{model_name}' is mapped more than once",
                        field=f"entrypoints.{index}.model_names",
                    )
                )
            claimed_models.add(identity)
            if model_name in reserved_models[api]:
                errors.append(
                    ValidationError(
                        f"Entrypoint model '{model_name}' conflicts with a "
                        "configured backend model",
                        field=f"entrypoints.{index}.model_names",
                        hint=(
                            "Use a distinct entrypoint model name; do not reuse "
                            "a configured backend model or provider model ID."
                        ),
                    )
                )
    entries = effective_entrypoints(config)
    for index, entrypoint in enumerate(config.entrypoints):
        if (
            entrypoint.api == "systemone"
            and entrypoint.allow_lossy_translation is not None
        ):
            errors.append(
                ValidationError(
                    "a systemone entrypoint translates no wire format",
                    field=f"entrypoints[{index}].allow_lossy_translation",
                )
            )
        if entrypoint.api == "systemone" and entrypoint.protection is not None:
            errors.append(
                ValidationError(
                    "a systemone entrypoint keeps no protection state",
                    field=f"entrypoints[{index}].protection",
                )
            )
        for key in ("review_model", "memory_model"):
            delegate = getattr(entrypoint, key)
            if not delegate:
                continue
            target = next(
                (
                    entry
                    for entry in entries
                    if (entry.api or "chat") == (entrypoint.api or "chat")
                    and delegate in entry.model_names
                ),
                None,
            )
            message = None
            if delegate in entrypoint.model_names:
                message = "cannot reference its own model name"
            elif target is None:
                api = entrypoint.api or "chat"
                message = f"unknown entrypoint model '{delegate}' in {api} API"
            elif target.review_model or target.memory_model:
                message = (
                    f"target '{delegate}' must not have a review_model or memory_model"
                )
            if message:
                errors.append(
                    ValidationError(message, field=f"entrypoints[{index}].{key}")
                )
    return errors


def validate_recipe_contracts(config: UserConfig) -> list[ValidationError]:
    recipe_names, errors = _recipe_name_contract(config)
    reserved_models = {}
    for api in ("chat", "systemone"):
        reserved_models[api], alias_errors = _reserved_routing_models(config, api)
        errors.extend(alias_errors)
    errors.extend(_validate_entrypoints(config, recipe_names, reserved_models))
    return errors
