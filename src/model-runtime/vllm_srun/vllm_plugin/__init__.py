"""A vLLM plugin that serves MOBIUS-1 Flash with ``vllm serve``, on vLLM's own ``/v1/systemone``.

vLLM takes the package for the plain Qwen3.5 it is built on. Installed beside
vLLM, this package's ``vllm.general_plugins`` entry point (``register``) reads
its ``decision_config.json`` and gives it the model class that runs its loop
(``model.py``) and the read strategy that writes its prompt (``strategy.py``).
A package of this format that the plugin cannot serve is refused at start, and
every other checkpoint loads as before.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from typing import Any

from ..families.mobius import qwen_layout
from ..recurrence import Recurrence

log = logging.getLogger(__name__)

ARCHITECTURE = "MobiusFlashForDecision"
FORMAT = "d4-code-readout-v1"


def layer_plan(
    recurrence: Recurrence | None, layers: int
) -> tuple[list[int], list[tuple[int, int, float]]]:
    """The stack as it runs: each layer's source in the checkpoint, and every pass of a loop as (first, end, step).

    A block that runs twice stands in the stack twice, so each pass has keys,
    values and recurrent states of its own.
    """
    if recurrence is None:
        return list(range(layers)), []
    if recurrence.questions_only:
        raise ValueError("a loop over the questions alone is not supported")
    sources: list[int] = []
    passes: list[tuple[int, int, float]] = []
    for start, stop, looped in recurrence.stages(layers):
        for step in recurrence.steps if looped else (None,):
            if step is not None:
                passes.append((len(sources), len(sources) + stop - start, step))
            sources += range(start, stop)
    return sources, passes


def adopt(config: Any, decision: Mapping[str, Any]) -> None:
    """Turn a package's Qwen3.5 config into the one ``model.py`` builds, or raise ``ValueError`` for one it cannot run."""
    for key, known in (
        ("format_id", FORMAT),
        ("layout", qwen_layout.LAYOUT),
        ("mode", "prefix_bidir"),
        ("header", "light"),
        ("readout_dtype", "float32"),
    ):
        if decision.get(key) != known:
            raise ValueError(
                f"decision_config.json's {key} is {decision.get(key)!r}; this plugin serves {known!r}"
            )
    scale = decision.get("logit_transform") or {}
    if (
        scale.get("multiplier", 1.0) != 1.0
        or scale.get("softcap") is not None
        or decision.get("final_logit_softcap") is not None
    ):
        raise ValueError("this plugin reads the answer codes without a scale or a cap")
    text = config.text_config
    if getattr(text, "mobius_sources", None) is None:
        layers = int(text.num_hidden_layers)
        loop = Recurrence.read(decision.get("recurrence"), layers)
        sources, text.mobius_passes = layer_plan(loop, layers)
        kinds = list(text.layer_types)
        text.layer_types = [kinds[source] for source in sources]
        text.num_hidden_layers = len(sources)
        text.mobius_sources = sources
    config.architectures = [ARCHITECTURE]
    config.mobius_decision = dict(decision)


def package_file(model: str, name: str, revision: str | None) -> str:
    """A file of the package, from its folder or the Hub's cache."""
    path = os.path.join(model, name)
    if os.path.isfile(path):
        return path
    from huggingface_hub import hf_hub_download

    return str(hf_hub_download(model, name, revision=revision))


def register() -> None:
    """Teach vLLM the package: which config is one, its model class, its serving checks and its read strategy."""
    try:
        from vllm import ModelRegistry
        from vllm.entrypoints.openai.decisions import strategies
        from vllm.model_executor.models import config as model_configs
        from vllm.transformers_utils import model_arch_config_convertor as arch_configs
        from vllm.transformers_utils.repo_utils import (
            file_or_path_exists,
            get_hf_file_to_dict,
        )

        base = arch_configs.Qwen3_5ModelArchConfigConvertor
        slots = model_configs.Qwen3_5ForSlotDecisionConfig
        from .strategy import MobiusStrategy
    except (ImportError, AttributeError) as error:
        log.warning("MOBIUS-1 Flash needs vLLM 0.36 or later: %s", error)
        return
    if ARCHITECTURE in strategies.READ_STRATEGIES:
        return

    class PackageConfig(base):  # type: ignore[misc, valid-type]
        def __init__(self, hf_config: Any, hf_text_config: Any, revision: Any = None):
            path = hf_config.name_or_path
            if (
                getattr(hf_config, "architectures", None)
                == ["Qwen3_5ForConditionalGeneration"]
                and path
                and file_or_path_exists(path, "decision_config.json", revision)
            ):
                decision = get_hf_file_to_dict("decision_config.json", path, revision)
                if str((decision or {}).get("format_id")).startswith("d4-"):
                    adopt(hf_config, decision)
            super().__init__(hf_config, hf_text_config, revision)

    class Config(slots):  # type: ignore[misc, valid-type]
        @staticmethod
        def verify_and_update_model_config(model_config: Any) -> None:
            """Text only: the package keeps its vision tower in a pack of its own, which vLLM does not read."""
            if model_config.multimodal_config is not None:
                model_config.multimodal_config.language_model_only = True

    for name, known in arch_configs.MODEL_ARCH_CONFIG_CONVERTORS.items():
        if known is base:
            arch_configs.MODEL_ARCH_CONFIG_CONVERTORS[name] = PackageConfig
    model_configs.MODELS_CONFIG_MAP[ARCHITECTURE] = Config
    ModelRegistry.register_model(
        ARCHITECTURE, f"{__name__}.model:MobiusFlashForDecision"
    )
    strategies.READ_STRATEGIES[ARCHITECTURE] = MobiusStrategy
