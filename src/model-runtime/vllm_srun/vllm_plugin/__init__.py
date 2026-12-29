"""A vLLM plugin that serves MOBIUS-1 and MOBIUS-1 Flash with ``vllm serve``, on vLLM's own ``/v1/systemone``.

vLLM takes a package for the plain Muse Glimmer or Qwen3.5 it is built on.
Installed beside vLLM, this package's ``vllm.general_plugins`` entry point
(``register``) reads its ``decision_config.json`` and gives it a model class
(``muse_glimmer.py``; ``model.py``, which runs Flash's loop) and the read
strategy that writes its prompt (``strategy.py``). A package of this format
that the plugin cannot serve, or not on this vLLM, is refused at start, and
every other checkpoint loads as before.
"""

from __future__ import annotations

import importlib
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..families.mobius import qwen_layout
from ..families.mobius.answers import read_temperatures
from ..families.mobius.family import MAX_POSITIONS
from ..recurrence import Recurrence

log = logging.getLogger(__name__)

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


def check(decision: Mapping[str, Any], **known: Any) -> None:
    """Raise ``ValueError`` for a package with another value of what the plugin's code is written for."""
    known = {
        "format_id": FORMAT,
        "mode": "prefix_bidir",
        "header": "light",
        "readout_dtype": "float32",
        **known,
    }
    for key, value in known.items():
        if decision.get(key) != value:
            raise ValueError(
                f"decision_config.json's {key} is {decision.get(key)!r}; this plugin serves {value!r}"
            )
    if not isinstance(decision.get("logit_transform"), Mapping):
        raise ValueError("decision_config.json has no logit_transform")


def adopt_flash(config: Any, decision: Mapping[str, Any]) -> None:
    """Turn a package's Qwen3.5 config into the one ``model.py`` builds, or raise ``ValueError`` for one it cannot run."""
    check(decision, base_family="qwen3_5", layout=qwen_layout.LAYOUT)
    text = config.text_config
    if getattr(text, "mobius_sources", None) is None:
        layers = int(text.num_hidden_layers)
        loop = Recurrence.read(decision.get("recurrence"), layers)
        sources, text.mobius_passes = layer_plan(loop, layers)
        kinds = list(text.layer_types)
        text.layer_types = [kinds[source] for source in sources]
        text.num_hidden_layers = len(sources)
        text.mobius_sources = sources


def adopt_mobius_1(config: Any, decision: Mapping[str, Any]) -> None:
    """Check that a package on Muse Glimmer is one that ``muse_glimmer.py`` runs."""
    check(decision, base_family="muse_glimmer", recurrence=None)
    window = config.text_config.sliding_window
    asked = (decision.get("mask") or {}).get("window", window)
    if asked != window:
        raise ValueError(
            f"decision_config.json's window is {asked}, but config.json's is {window}"
        )


def package_file(model: str, name: str, revision: str | None) -> str:
    """A file of the package, from its folder or the Hub's cache."""
    path = os.path.join(model, name)
    if os.path.isfile(path):
        return path
    if os.path.isdir(model):
        raise ValueError(f"{model} has no {name}")
    from huggingface_hub import hf_hub_download

    return str(hf_hub_download(model, name, revision=revision))


def prompt_folder(model_config: Any) -> Path:
    """The folder with the files that ``prompt.Prompt`` reads."""
    source = model_config.tokenizer or model_config.model
    revision = model_config.tokenizer_revision
    package_file(source, "chat_template.jinja", revision)
    return Path(package_file(source, "tokenizer.json", revision)).parent


def adopting(base: Any, served: Served) -> Any:
    """``base``, vLLM's reader of a model type's config, which also finds this format's packages among those that
    name the plain class or, by an override, the plugin's."""
    from vllm.transformers_utils.repo_utils import (
        file_or_path_exists,
        get_hf_file_to_dict,
    )

    class PackageConfig(base):  # type: ignore[misc]
        def __init__(self, hf_config: Any, hf_text_config: Any, revision: Any = None):
            path = hf_config.name_or_path
            if (
                getattr(hf_config, "architectures", None)
                in ([served.plain], [served.architecture])
                and not hasattr(hf_config, "mobius_decision")
                and path
                and file_or_path_exists(path, "decision_config.json", revision)
            ):
                decision = get_hf_file_to_dict("decision_config.json", path, revision)
                if str((decision or {}).get("format_id")).startswith("d4-"):
                    served.adopt(hf_config, decision)
                    hf_config.architectures = [served.architecture]
                    hf_config.mobius_decision = dict(decision)
            super().__init__(hf_config, hf_text_config, revision)

    return PackageConfig


def prepare(model_config: Any) -> None:
    """Text only: a package keeps its vision tower in a pack of its own, which vLLM does not read. What the prompt
    needs is checked here, since an error in the read strategy only turns the decision endpoints off.
    """
    from .prompt import Prompt

    if model_config.multimodal_config is not None:
        model_config.multimodal_config.language_model_only = True
    decision = model_config.hf_config.mobius_decision
    Prompt(prompt_folder(model_config), decision)
    read_temperatures(decision.get("temperature"))
    if model_config.max_model_len > MAX_POSITIONS:
        log.warning(
            "max_model_len is %s, the most this model reads", f"{MAX_POSITIONS:,}"
        )
        model_config.max_model_len = MAX_POSITIONS


def flash_config(configs: Any) -> Any:
    """MOBIUS-1 Flash's serving checks, on vLLM's own for a Qwen3.5 slot model."""

    class FlashConfig(configs.Qwen3_5ForSlotDecisionConfig):  # type: ignore[misc]
        @staticmethod
        def verify_and_update_model_config(model_config: Any) -> None:
            prepare(model_config)

    return FlashConfig


def mobius_1_config(configs: Any) -> Any:
    """MOBIUS-1's serving checks. ``ImportError`` or ``AttributeError`` where vLLM lacks what they or the model use."""
    importlib.import_module("vllm.model_executor.models.muse_glimmer")
    prefix_lm = configs._verify_prefix_lm_serving
    segments = configs._doc_segments_backend

    class Mobius1Config(configs.VerifyAndUpdateConfig):  # type: ignore[misc]
        @staticmethod
        def verify_and_update_model_config(model_config: Any) -> None:
            quantized = model_config.quantization or getattr(
                model_config.hf_config, "quantization_config", None
            )
            if quantized or str(model_config.dtype) != "torch.bfloat16":
                raise ValueError("this plugin serves MOBIUS-1 in BF16 only")
            prepare(model_config)

        @staticmethod
        def verify_and_update_config(vllm_config: Any) -> None:
            if vllm_config.parallel_config.world_size != 1:
                raise ValueError("this plugin runs MOBIUS-1 on one GPU")
            scheduler = vllm_config.scheduler_config
            # Without it the sliding layers would join the full-attention layers' cache group.
            flag = scheduler.disable_hybrid_kv_cache_manager
            unsupported = {"--disable-hybrid-kv-cache-manager": flag}
            prefix_lm(vllm_config, unsupported, segments(vllm_config))
            # vLLM then raises instead of turning that cache manager off.
            scheduler.disable_hybrid_kv_cache_manager = False

    return Mobius1Config


@dataclass(frozen=True)
class Served:
    """A model this plugin serves: the config vLLM knows its package by, and what it gets instead."""

    name: str
    needs: str
    model_type: str
    plain: str
    architecture: str
    model: str
    adopt: Callable[[Any, Mapping[str, Any]], None]
    config: Callable[[Any], Any]


SERVED = (
    Served(
        "MOBIUS-1 Flash",
        "vLLM 0.36 or later",
        "qwen3_5",
        "Qwen3_5ForConditionalGeneration",
        "MobiusFlashForDecision",
        "model:MobiusFlashForDecision",
        adopt_flash,
        flash_config,
    ),
    Served(
        "MOBIUS-1",
        "vLLM 0.36.0",
        "muse_glimmer",
        "MuseGlimmerForConditionalGeneration",
        "MobiusForDecision",
        "muse_glimmer:MobiusForDecision",
        adopt_mobius_1,
        mobius_1_config,
    ),
)


def refusing(served: Served, reason: str) -> Served:
    """``served`` where this vLLM cannot run it. Left to vLLM, its package would start as the plain model."""

    def adopt(config: Any, decision: Mapping[str, Any]) -> None:
        raise ValueError(f"{reason}. VLLM_PLUGINS=none starts vLLM without this plugin")

    return replace(served, adopt=adopt)


def register() -> None:
    """Teach vLLM the packages: which config is one, its model class, its serving checks and its read strategy."""
    try:
        # First: vLLM's other modules import one another, and through this they load in an order that works.
        from vllm import ModelRegistry
        from vllm.transformers_utils import model_arch_config_convertor as readers

        known = readers.MODEL_ARCH_CONFIG_CONVERTORS
        plain = readers.ModelArchConfigConvertorBase
    except (ImportError, AttributeError) as error:
        log.warning("MOBIUS-1 and MOBIUS-1 Flash need vLLM 0.36.0: %s", error)
        return
    for served in SERVED:
        reader = known.get(served.model_type, plain)
        try:
            from vllm.entrypoints.openai.decisions import strategies
            from vllm.model_executor.models import config as configs

            from .strategy import MobiusStrategy

            config = served.config(configs)
        except (ImportError, AttributeError) as error:
            reason = f"{served.name} needs {served.needs}: {error}"
            log.warning(reason)
            known[served.model_type] = adopting(reader, refusing(served, reason))
            continue
        if served.architecture in strategies.READ_STRATEGIES:
            continue
        known[served.model_type] = adopting(reader, served)
        configs.MODELS_CONFIG_MAP[served.architecture] = config
        ModelRegistry.register_model(served.architecture, f"{__name__}.{served.model}")
        strategies.READ_STRATEGIES[served.architecture] = MobiusStrategy
