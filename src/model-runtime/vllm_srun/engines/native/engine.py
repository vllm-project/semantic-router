"""The native PyTorch engine: builds a backbone from a ``ModelSpec`` and runs it on one device."""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any, ClassVar, TypeVar, cast

import numpy as np
import torch
from torch import nn

from ...accel import onednn, zentorch
from ...accel.kernels import CONTIGUOUS, KernelSet
from ...accel.transposed_linear import TransposedLinear
from ...accel.widened_linear import hold_stored
from ...plugins.base import (
    Accelerator,
    AdapterGate,
    BackboneSpec,
    BranchBatch,
    BranchReads,
    DeviceInfo,
    EncoderBatch,
    EncoderOutput,
    Engine,
    EngineModel,
    EngineOptions,
    ForwardBatch,
    ForwardOutput,
    ImageInputs,
    ModelSpec,
    ModuleT,
    SegmentBatch,
    TreeBatch,
    TreeOutput,
)
from ...scheduler import yielding
from ...scheduler.planner import padded
from ...split import Split
from . import fast, models, quantized
from . import threads as adaptive_threads
from .adapters import load_adapter_network
from .contexts import Contexts, byte_limit
from .encoder import EncoderGraphs, graph_module
from .models import branch as branch_module
from .models.branch import (
    CAUSAL,
    LAYOUTS,
    PREFIX_BIDIR,
    Branches,
    StaticBranches,
    pack_layout,
    static_layout,
)
from .models.branch_lora import Route, attach_branch
from .models.common import RMS_NORMS
from .models.forest import ForestShape
from .models.gated_lora import Gate, attach_gated
from .models.lora import attach, fold_scaling
from .models.packed import Packed, packed_unavailable
from .models.qwen3_5 import MODEL_TYPE, Qwen3_5Backbone, noncausal_masks, rope_index
from .models.qwen3_5_decode import greedy, pad_batch
from .models.segments import (
    Keeper,
    Kept,
    Level,
    StaticKeeper,
    Store,
    copied,
    keep_layout,
    keep_roots,
)
from .models.static_segments import (
    Memories,
    Segment,
    StaticSegments,
    segment_layout,
)
from .models.tree import Tree
from .reduced import (
    REDUCED_AUTOCAST,
    linear_bytes,
    reduced_view,
    shared_view,
    unavailable,
)
from .weights import (
    cast_parameters,
    keep_linear_bf16,
    lay_out_linears,
    load_adapter,
    load_backbone,
)

_T = TypeVar("_T")

# FLA's gated-delta kernels index q / k / v with 32-bit offsets: one forward's stay within 2**30 elements.
GATED_DELTA_ELEMENTS = 2**30 - 1
# Branched forwards replay their static layout up to this many rows: their host work (two
# gated-delta calls per layer, the gathers) stays a large share of a forward to longer lengths,
# on a backbone of at most NARROW_HIDDEN features to NARROW_BRANCH_GRAPH_TOKENS rows.
BRANCH_GRAPH_TOKENS = fast.MAX_GRAPH_TOKENS
NARROW_BRANCH_GRAPH_TOKENS = 16384
NARROW_HIDDEN = 2048
# A wider backbone's forward of more rows than this gains little from a replay, and under mixed traffic its shape
# rarely comes back: it is captured the second time it runs, a shorter one the first.
WIDE_FIRST_CAPTURE_TOKENS = 1024
BRANCH_GRAPH_BYTES = 16 << 30
# A tree of segments replays from graphs of its own; its shapes have more dimensions, so one is captured the second
# time it runs (``models/static_segments.py``).
SEGMENT_GRAPH_BYTES = 8 << 30
# Of the memory free at a runner's first capture, what the branched forwards' graphs may take beside a runner for
# trees, and that one: half of it together, the rest is for eager forwards and kept states.
SHARES = (1 / 3, 1 / 6)


def branch_graph_tokens(backbone: Any) -> int:
    """The rows up to which a backbone's branched forwards replay graphs (``BRANCH_GRAPH_TOKENS``)."""
    config = getattr(backbone, "config", None)
    hidden = config.get("hidden_size") if isinstance(config, dict) else None
    if isinstance(hidden, int) and hidden <= NARROW_HIDDEN:
        return NARROW_BRANCH_GRAPH_TOKENS
    return BRANCH_GRAPH_TOKENS


def first_capture_tokens(backbone: Any) -> int:
    """The rows up to which a branched forward is captured the first time its bucket runs."""
    config = getattr(backbone, "config", None)
    hidden = config.get("hidden_size") if isinstance(config, dict) else None
    wide = isinstance(hidden, int) and hidden > NARROW_HIDDEN
    return WIDE_FIRST_CAPTURE_TOKENS if wide else BRANCH_GRAPH_TOKENS


def by_placeholder(
    shown: Iterable[tuple[torch.Tensor, int]],
) -> tuple[tuple[torch.Tensor, int] | None, tuple[torch.Tensor, int] | None]:
    """The media features of a forward's states, given in the states' order, joined for each placeholder token: the
    two inputs of ``embed``. One state's token may be another's than the next one's (a picture's, a clip's).
    """
    found: dict[int, list[torch.Tensor]] = {}
    for features, token in shown:
        found.setdefault(token, []).append(features)
    joined: list[tuple[torch.Tensor, int] | None] = [
        (torch.cat(parts), token) for token, parts in found.items()
    ]
    first, second = joined + [None] * (2 - len(joined))
    return first, second


def graph_receipt(graphs: dict[str | None, EncoderGraphs]) -> dict[str, Any]:
    """The backbone's graph statistics, each branch's under ``branches``."""
    out = graphs[None].receipt()
    branches = {name: g.receipt() for name, g in graphs.items() if name is not None}
    if branches:
        out["branches"] = branches
    return out


def language_model_head(backbone: nn.Module, spec: ModelSpec) -> torch.Tensor | None:
    """The spec's LM head on ``backbone``'s device and embedding dtype, or None when it names none.

    A tied head is the input embedding itself. A grafted head is read from its file and cast;
    it is not a backbone parameter, so the base package's parameter count is unchanged.
    """
    head = spec.backbone.lm_head
    if head is None:
        return None
    embedding = getattr(backbone, "embed_tokens", None)
    if not isinstance(embedding, nn.Embedding):
        raise ValueError(f"{spec.name} has an LM head and no input embedding")
    weight = embedding.weight
    if head.tied:
        if spec.backbone.config.get("tie_word_embeddings", True) is False:
            raise ValueError(
                f"{spec.name} refuses a tied LM head on an untied embedding"
            )
        return weight
    if head.weight_file is None:
        raise ValueError(f"{spec.name} grafted LM head names no weight file")
    from safetensors.torch import load_file

    try:
        stored = load_file(str(head.weight_file))[head.tensor]
    except (OSError, KeyError) as exc:
        raise ValueError(
            f"{spec.name} grafted LM head {head.weight_file.name} has no {head.tensor}"
        ) from exc
    grafted = stored.to(device=weight.device, dtype=weight.dtype)
    if tuple(grafted.shape) != tuple(weight.shape):
        raise ValueError(
            f"{spec.name} grafted LM head shape {tuple(grafted.shape)} "
            f"does not match the embedding {tuple(weight.shape)}"
        )
    return grafted


def _bound_kernel(kernels: KernelSet, name: str) -> Callable[..., Any] | None:
    """The kernel ``name``, re-checking permission when an approximate one runs.

    Exact kernels stay direct; an approximate selection returns ``None`` when
    ``kernels.allows(name)`` turns false at dispatch (``generate`` clears it for
    its greedy label text), so the module's reference fallback runs.
    """
    try:
        kernel = kernels.select(name)
    except KeyError:
        return None
    if kernel.exact:
        return kernel.fn

    def dispatch(*args: Any, **kwargs: Any) -> Any:
        return kernel.fn(*args, **kwargs) if kernels.allows(name) else None

    return dispatch


class NativeEngineModel(EngineModel):
    spec: ModelSpec

    def __init__(
        self,
        backbone: nn.Module,
        accelerator: Accelerator,
        device_info: DeviceInfo,
        spec: ModelSpec,
        options: EngineOptions,
        residency: dict[str, int] | None,
        branches: dict[str, nn.Module] | None = None,
        reduced_kind: str | None = None,
        towers: dict[str, nn.Module] | None = None,
    ):
        """``reduced_kind`` asks for a reduced copy of every layer stack, which batches that merge requests run (``reduced.py``).

        A copy the device cannot run is skipped, and the receipt says why.
        ``towers`` are the model's other backbones (``ModelSpec.towers``).
        """
        self.backbone = backbone
        self.branches = branches or {}
        self.towers = towers or {}
        self.accelerator = accelerator
        self.device_info = device_info
        self.device = accelerator.torch_device(device_info)
        self.spec = spec
        self.options = options
        # Gated adapters wrap the placed backbone's Linears before any view or layout copies them.
        self.gate = Gate()
        self.lm_head = language_model_head(backbone, spec)
        # generate runs on the request thread, forwards on the worker. One lock, so they never share the backbone.
        self._backbone_lock = threading.Lock()
        self.gated = (
            attach_gated(backbone, spec.backbone.gated, self.gate, self.device)
            if spec.backbone.gated
            else {}
        )
        self.route = Route()
        # Branch adapters wrap a view of the backbone (its weights shared) where adapted rows have a forward of their
        # own (``segments``), so the backbone keeps its fused layers and graphs; else the backbone itself.
        self.adapted: nn.Module | None = None
        self.branch_adapters: dict[str, int] = {}
        if spec.backbone.branch_adapters:
            self.adapted = shared_view(backbone) if self.supports_segments else backbone
            self.branch_adapters = attach_branch(
                self.adapted, spec.backbone.branch_adapters, self.route, self.device
            )
        self.residency = residency
        self.reduced_kind = reduced_kind
        self.reduced_skipped = (
            None
            if reduced_kind is None
            else unavailable(reduced_kind, self.device, device_info.bf16)
        )
        # An encoder's LoRA layers drop their scaling multiply (exact; a decoder's GPU fast path
        # takes lean LoRA instead). Before the views, which copy the factors.
        folded = (
            sum(fold_scaling(module) for module in self.stacks().values())
            if spec.encoder
            else 0
        )
        # Views are taken before the linears are laid out: they copy nn.Linear layers.
        self.reduced: dict[str | None, nn.Module] = (
            {}
            if reduced_kind is None or self.reduced_skipped
            else {
                name: reduced_view(module, reduced_kind)
                for name, module in self.stacks().items()
            }
        )
        self.kernels = accelerator.kernels(device_info)
        # Consent is per device class: a record on one says nothing about the
        # other, and a frozenset consents to some slots only. The accelerator
        # scope narrows consent further when a record covers only some of the
        # device class's accelerators (or only some targets of one: an NPU SoC).
        self.kernels.consent(
            spec.dtype.consents_on(
                accelerator.name,
                self.device.type == "cpu",
                accelerator.kernel_target(device_info),
            ),
            options.exact_kernels_only,
        )
        self.kernels.use_variants(spec.kernel_variants)
        if options.batch_invariant:
            self.invariant_gaps = self.kernels.use_invariant()
        # Unpadded noncausal forwards longer than a graph holds attend to every key;
        # measured on CUDA only, so ROCm keeps the mask.
        self.unmasked_above = (
            fast.MAX_GRAPH_TOKENS
            if self.kernels.allow_approximate
            and self.device.type == "cuda"
            and torch.version.hip is None
            else None
        )
        fused_int4 = self.kernels.allow_approximate and torch.version.hip is None
        nvfp4: list[quantized.NVFP4Linear] = []
        for layer in self._quantized():
            if isinstance(layer, quantized.Int4Linear):
                layer.fused = fused_int4 and self.device.type == "cuda"
            elif isinstance(layer, quantized.Float8Linear):
                layer.unscaled_product &= self.kernels.allow_approximate
            elif isinstance(layer, quantized.NVFP4Linear):
                nvfp4.append(layer)
        self.fast: dict[str, Any] = {"lora_folded": folded} if folded else {}
        self.linear = self.kernels.select("linear")
        self.keeps_stored = options.keep_stored
        if self.keeps_stored:
            self.fast["linear_weights"] = "bfloat16, widened to float32"
        if self._lays_out_linears:
            laid: dict[tuple[int, int | None], nn.Module] = (
                {}
            )  # one layout per shared weight
            for module in (backbone, *self.branches.values(), *self.towers.values()):
                lay_out_linears(module, self.linear.fn, laid)
        self._cpu_threads = options.threads or torch.get_num_threads()
        # Contiguous GeGLU, norms and unpadded uniform attention grids
        # (``packed(uniform=True)``) compute each row the same in any batch;
        # whether the packed linears do depends on the oneDNN build, the
        # product shape and the thread count, so it is measured on this
        # model's own layers (``onednn.invariant``) rather than assumed.
        self.batch_invariant = (
            spec.encoder
            and self.device.type == "cpu"
            and self.linear.variant == onednn.PACKED
            and self.kernels.select("geglu").variant == CONTIGUOUS
            and self._packed_invariant()
        )
        normalize = _bound_kernel(self.kernels, "rms_norm")
        if normalize is None:
            raise KeyError("no kernel registered for 'rms_norm' on this device")
        views = [] if self.adapted in (None, backbone) else [self.adapted]
        for module in (
            *self.stacks().values(),
            *self.reduced.values(),
            *self.towers.values(),
            *views,
        ):
            cast(models.Backbone, module).kernels = self.kernels
            for norm in module.modules():
                if isinstance(norm, RMS_NORMS):
                    norm.normalize = normalize
        # The states kept between branched forwards, made when a batch first names one.
        self.contexts: Contexts[Any] | None = None
        self.masks: fast.Masks | None = None
        self.graphs: fast.Graphs | None = None
        self.branch_graphs: fast.Graphs | None = None
        self.segment_graphs: fast.Graphs | None = None
        self.stage_graphs: fast.StageGraphs | None = None
        self.noncausal_graphs: fast.Graphs | None = None
        self.threads_resolver = (
            adaptive_threads.AdaptiveThreads(
                self._cpu_threads, serve=adaptive_threads.serving_enabled()
            )
            if self.device.type == "cpu" and adaptive_threads.enabled()
            else None
        )
        self.encoder_graphs: dict[str | None, EncoderGraphs] = {}
        self.reduced_graphs: dict[str | None, EncoderGraphs] = {}
        self.noncausal = bool(getattr(backbone, "noncausal", False))
        # Why merged forwards cannot pack their rows here (``models/packed.py``); None when they can.
        self.packed_reason = (
            "encoders pack rows through encode"
            if spec.encoder
            else packed_unavailable(backbone, self.kernels)
        )
        if self.gated:
            self.fast["gated_adapters"] = self.gated
        if self.branch_adapters and self.adapted is backbone:
            # Branched forwards run the dynamic layout with their routes.
            self.fast["branch_adapters"] = self.branch_adapters
            if self.device.type == "cuda":
                self.fast["fast_path_skipped"] = "branch adapters run eager"
        elif options.split is not None:
            if self.device.type == "cuda":
                self._install_split()
        elif self.device.type == "cuda" and not spec.encoder:
            self._install_fast()
            if self.adapted is not None:
                # The view's layers call the wrapped Linears, so they fuse as the backbone's do.
                self.fast["adapted_fused_layers"] = (
                    fast.install_fused(self.adapted)
                    if self.fast.get("fused_layers")
                    else 0
                )
        if self.branch_adapters:
            self.fast["branch_adapters"] = self.branch_adapters
        if (
            nvfp4
            and self.kernels.allow_approximate
            and (self.graphs or self.branch_graphs)
        ):
            # only graph captures take FlashInfer's product (``accel/flashinfer_nvfp4.py``)
            self.fast["nvfp4_product"] = quantized.use_flashinfer(nvfp4, self.device)
        if spec.encoder and options.graphs and graph_module(self.device) is not None:
            self.encoder_graphs = {
                name: EncoderGraphs(cast(models.EncoderBackbone, module), self.device)
                for name, module in self.stacks().items()
            }
            self.reduced_graphs = {
                name: EncoderGraphs(cast(models.EncoderBackbone, view), self.device)
                for name, view in self.reduced.items()
            }

    def stacks(self) -> dict[str | None, nn.Module]:
        """Every layer stack by branch name; ``None`` is the backbone's own."""
        return {None: self.backbone} | self.branches

    def _install_fast(self) -> None:
        """The exact GPU fast path (``fast.py``): fused layers, lean LoRA, host masks and graphs.

        A noncausal backbone builds its masks per forward as ``noncausal_masks``
        does (``fast.NoncausalMasks``), so its graphs capture those. A
        block-masked (state-once) backbone takes only the fused layers and
        builds its row masks per forward (``state_once_mask``); its branched
        forwards replay their own graphs (``branch_graphs``), and so do its
        noncausal forwards (``noncausal_graphs``), under ``fast.NoncausalMasks``.
        """
        options, backbone = self.options, self.backbone
        gate = self.gate if self.gated else None
        if options.fused_kernels:
            reason = fast.fused_unavailable(backbone, self.kernels)
            self.fast["fused_layers"] = 0 if reason else fast.install_fused(backbone)
            if reason:
                self.fast["fused_skipped"] = reason
        graphs = options.graphs and quantized.capture_safe(backbone)
        if options.graphs and not graphs:
            self.fast["graphs_skipped"] = (
                "Ada's per-row FP8 product needs PyTorch 2.12 in a graph"
            )
        state_once = getattr(backbone, "state_once", False)
        if graphs and (state_once or self._rows_branch()):
            # Branched forwards, and a noncausal backbone's packed rows (``_rows_static``), replay per
            # bucket (``models/branch.py`` ``static_layout``). A short
            # bucket (``first_capture_tokens``) is captured the first time it runs: its capture
            # costs a few short forwards, and such buckets (concurrent short requests) recur. A
            # longer one is captured the second time, so a bucket seen once runs eager.
            trees = self.supports_segments
            self.branch_graphs = fast.Graphs(
                backbone,
                cast(Any, None),
                max_tokens=branch_graph_tokens(backbone),
                max_bytes=BRANCH_GRAPH_BYTES,
                first_capture_tokens=first_capture_tokens(backbone),
                shared=True,
                share=SHARES[0] if trees else 0.5,
            )
            if trees:
                self.segment_graphs = fast.Graphs(
                    backbone,
                    cast(Any, None),
                    max_tokens=branch_graph_tokens(backbone),
                    max_bytes=SEGMENT_GRAPH_BYTES,
                    shared=True,
                    share=SHARES[1],
                )
        if graphs and state_once:
            self.noncausal_graphs = fast.Graphs(
                backbone, fast.NoncausalMasks(self.unmasked_above), gate=gate
            )
        if not self.noncausal and getattr(backbone, "layout", "causal") != "causal":
            return
        if (
            self.spec.backbone.lora is not None
            and self.residency is not None
            and not self.noncausal
        ):
            self.fast["lora"] = fast.install_lean_lora(backbone)
        if options.fused_kernels or options.graphs:
            self.masks = (
                fast.NoncausalMasks(self.unmasked_above)
                if self.noncausal
                else fast.Masks()
            )
        if graphs:
            assert self.masks is not None
            self.graphs = fast.Graphs(backbone, self.masks, gate=gate)

    def _install_split(self) -> None:
        """A split backbone's fused layers and, when causal, its graphs, each stage's on its own device (``fast.StageGraphs``)."""
        options, backbone = self.options, cast(Qwen3_5Backbone, self.backbone)
        if options.fused_kernels:
            reason = fast.fused_unavailable(backbone, self.kernels)
            self.fast["fused_layers"] = 0 if reason else fast.install_fused(backbone)
            if reason:
                self.fast["fused_skipped"] = reason
        if not options.graphs or backbone.layout != "causal":
            return
        if not quantized.capture_safe(backbone):
            self.fast["graphs_skipped"] = (
                "Ada's per-row FP8 product needs PyTorch 2.12 in a graph"
            )
            return
        self.stage_graphs = fast.StageGraphs(backbone, fast.Masks())

    def receipt(self) -> dict[str, Any]:
        """What runs this model: kernels, fast-path pieces and graph statistics."""
        out: dict[str, Any] = {"kernels": self.kernels.describe(), **self.fast}
        if not self.spec.encoder:
            out["packed"] = (
                {"attention": self.kernels.preferred_source("varlen_attention")}
                if self.packed_reason is None
                else {"skipped": self.packed_reason}
            )
        if self.graphs is not None:
            out["graphs"] = self.graphs.receipt()
        if self.stage_graphs is not None:
            out["graphs"] = self.stage_graphs.receipt()
        if self.branch_graphs is not None:
            out["branch_graphs"] = self.branch_graphs.receipt()
        if self.segment_graphs is not None:
            out["segment_graphs"] = self.segment_graphs.receipt()
        if self.noncausal_graphs is not None:
            out["noncausal_graphs"] = self.noncausal_graphs.receipt()
        if self.encoder_graphs:
            out["encoder_graphs"] = graph_receipt(self.encoder_graphs)
        if self.reduced:
            out["reduced"] = {
                "kind": self.reduced_kind,
                "bytes": sum(linear_bytes(view) for view in self.reduced.values()),
                **(
                    {"encoder_graphs": graph_receipt(self.reduced_graphs)}
                    if self.reduced_graphs
                    else {}
                ),
            }
        elif self.reduced_skipped:
            out["reduced"] = {
                "kind": self.reduced_kind,
                "skipped": self.reduced_skipped,
            }
        return out

    def autocast(self) -> AbstractContextManager[Any]:
        if self.device.type == "cpu":
            from contextlib import nullcontext

            return nullcontext()
        return self.accelerator.autocast(self.device_info, self.spec.dtype.autocast)

    def reduced_autocast(self) -> AbstractContextManager[Any]:
        """The reduced copy's compute dtype: BF16 autocast for BF16 copies, none otherwise."""
        dtype = REDUCED_AUTOCAST.get(self.reduced_kind or "")
        if dtype is None:
            from contextlib import nullcontext

            return nullcontext()
        if self.device.type == "cpu":
            return torch.autocast("cpu", dtype=dtype)
        return self.accelerator.autocast(self.device_info, "bfloat16")

    supports_shared_context = True

    @property
    def replays_graphs(self) -> bool:
        return self.graphs is not None or self.stage_graphs is not None

    def replays_shape(
        self, rows: int, width: int, padded: bool, adapter: AdapterGate | None = None
    ) -> bool:
        if self.graphs is None:
            return False
        with self.gate.on(adapter):
            return self.graphs.admits_rows(rows, width, padded)

    @property
    def approximate_kernels(self) -> bool:
        return any(
            not self.kernels.select(name).exact
            for name in self.kernels.available
            if self.kernels.has(name)
        )

    def _run_tree(
        self, prefix: torch.Tensor, suffixes: list[torch.Tensor], padded_exact: bool
    ) -> torch.Tensor:
        """The prefix once and every suffix from it, packed in one row; the suffix rows ``[n, width, H]``."""
        lengths = [len(suffix) for suffix in suffixes]
        packed = torch.cat([prefix, *suffixes])[None].to(self.device)
        tree = Tree(
            len(prefix), lengths, padded(max(lengths)), self.device, padded_exact
        )
        hidden = cast(models.TreeBackbone, self.backbone).forward_tree(packed, tree)
        return tree.rows(hidden[0, len(prefix) :])

    def _forward_tree(self, batch: ForwardBatch) -> ForwardOutput:
        """The batch as one shared-context tree: its first ``shared_prefix`` tokens computed once."""
        prefix, lengths = batch.shared_prefix, batch.lengths
        ids = batch.input_ids
        gather = (batch.gather - prefix).clamp(min=0).to(self.device)
        query = (batch.query - prefix).to(self.device)
        with torch.inference_mode(), self.autocast():
            rows_hidden = self._run_tree(
                ids[0, :prefix],
                [ids[row, prefix:length] for row, length in enumerate(lengths)],
                padded_exact=any(length != padded(max(lengths)) for length in lengths),
            )
            rows = torch.arange(rows_hidden.shape[0], device=rows_hidden.device)
            gathered = rows_hidden[rows[:, None], gather]
            queried = rows_hidden[rows, query]
        return ForwardOutput(gathered=gathered, query=queried)

    def tree(self, batch: TreeBatch) -> TreeOutput:
        method = "forward_forest" if batch.layout == "rows" else "forward_tree"
        if not hasattr(self.backbone, method):
            raise NotImplementedError(
                f"the native {self.spec.backbone.model_type!r} backbone has no {batch.layout} tree forward"
            )
        width = max(len(block) for block in batch.blocks)
        with torch.inference_mode(), self.autocast():
            if batch.layout == "rows":
                return TreeOutput(hidden=self._tree_rows(batch))
            hidden = None
            for owner, prefix in enumerate(batch.prefixes):
                members = [i for i, o in enumerate(batch.owners) if o == owner]
                if not members:
                    continue
                rows = self._run_tree(
                    torch.tensor(prefix, dtype=torch.long),
                    [torch.tensor(batch.blocks[i], dtype=torch.long) for i in members],
                    padded_exact=False,
                )
                if hidden is None:
                    hidden = rows.new_zeros((len(batch.blocks), width, rows.shape[-1]))
                span = min(width, rows.shape[1])
                hidden[members, :span] = rows[:, :span]
        assert hidden is not None
        return TreeOutput(hidden=hidden)

    def _tree_rows(self, batch: TreeBatch) -> torch.Tensor:
        """``layout: rows``: left-padded prefix rows and right-padded blocks (``models/forest.py``)."""

        def padded_rows(
            sequences: list[list[int]], left: bool
        ) -> tuple[torch.Tensor, torch.Tensor]:
            width = max(len(sequence) for sequence in sequences)
            ids = torch.zeros((len(sequences), width), dtype=torch.long)
            mask = torch.zeros((len(sequences), width), dtype=torch.long)
            for row, sequence in enumerate(sequences):
                cut = (
                    slice(width - len(sequence), width)
                    if left
                    else slice(0, len(sequence))
                )
                ids[row, cut] = torch.tensor(sequence, dtype=torch.long)
                mask[row, cut] = 1
            return ids.to(self.device), mask.to(self.device)

        prefix_ids, prefix_mask = padded_rows(batch.prefixes, left=True)
        block_ids, block_mask = padded_rows(batch.blocks, left=False)
        width = prefix_ids.shape[1]
        shape = ForestShape(
            tuple(width - len(prefix) for prefix in batch.prefixes),
            tuple(len(block) for block in batch.blocks),
            tuple(batch.owners),
        )
        owner = torch.tensor(batch.owners, dtype=torch.long, device=self.device)
        backbone = cast(models.ForestBackbone, self.backbone)

        def blocks_of(
            prefix_ids: torch.Tensor,
            prefix_mask: torch.Tensor,
            block_ids: torch.Tensor,
            block_mask: torch.Tensor,
            owner: torch.Tensor,
        ) -> torch.Tensor:
            return backbone.forward_forest(
                prefix_ids, prefix_mask, block_ids, block_mask, owner, shape
            )[1]

        inputs = (prefix_ids, prefix_mask, block_ids, block_mask, owner)
        # ROCm keeps forests eager: an eager forward while a forest graph is
        # alive faults there (docs/records/cuda-vela-forest-graphs.md).
        if self.graphs is None or torch.version.hip is not None:
            return blocks_of(*inputs)
        # A replay writes the graph's one output buffer, so the caller gets a copy.
        return self.graphs.run(
            ("forest", prefix_ids.shape, block_ids.shape, shape),
            inputs,
            blocks_of,
            prefix_ids.numel() + block_ids.numel(),
        ).clone()

    def begin_traffic(self) -> None:
        """Start thread exploration; called once the startup golden check has passed."""
        if self.threads_resolver is not None:
            self.threads_resolver.start()

    @staticmethod
    def _bit_equal(a: Any, b: Any) -> bool:
        """Bit-for-bit equality over the engines' output dataclasses.

        Encoder outputs carry dicts of tensors (per-layer hidden states), so
        dicts recurse like every other container; only scalars ever reach
        ``==``.
        """
        if type(a) is not type(b):
            return False
        if isinstance(a, torch.Tensor):
            return torch.equal(a, b)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(
                NativeEngineModel._bit_equal(x, y) for x, y in zip(a, b, strict=True)
            )
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(
                NativeEngineModel._bit_equal(a[key], b[key]) for key in a
            )
        fields = getattr(a, "__dataclass_fields__", None)
        if fields:
            return all(
                NativeEngineModel._bit_equal(getattr(a, f), getattr(b, f))
                for f in fields
            )
        return bool(a == b)

    def _with_threads(self, tokens: int, run: Callable[[], _T]) -> _T:
        """Run one batch under the resolver's thread discipline.

        The served answer always comes from the configured count. Exploration
        times the allowed counts against it in shadow passes that must
        reproduce the served answer bit for bit. The serving pass pays cold
        caches, so its timing is discarded: every configured-count sample in
        the table is a warm pass timed beside the warm shadows, and the
        shadow restores the configured count before it returns, so
        everything after the engine — a family's readout included — never
        inherits the shadow's team size. Past adoption the table is final:
        level 2 serves the learned count, level 1 keeps the configured
        count serving, and both run exactly one pass per request.
        """
        resolver = self.threads_resolver
        if resolver is None:
            return self._untimed(run)
        count = resolver.pick(tokens)
        if resolver.adopted:
            # The table is final — one pass, nothing left to measure.
            # Level 2 serves the learned count; level 1 keeps serving the
            # configured one.
            adaptive_threads.CpuTeam.apply(count if resolver.serving else resolver.base)
            return run()
        base = resolver.base
        # Exploring: the configured count serves; another count only shadows.
        adaptive_threads.CpuTeam.apply(base)
        started = time.perf_counter()
        try:
            result = run()
        finally:
            pass  # the serving pass pays cold caches; its timing is discarded
        if count != base:
            adaptive_threads.CpuTeam.apply(count)
            started = time.perf_counter()
            try:
                shadow = run()
            finally:
                shadow_ms = (time.perf_counter() - started) * 1000.0
                adaptive_threads.CpuTeam.apply(base)
            resolver.record(tokens, shadow_ms, exact=self._bit_equal(result, shadow))
        # A warm configured-count pass, timed beside the warm shadow: the
        # caches both just built, so the counts compare evenly.
        started = time.perf_counter()
        run()
        resolver.record_base(tokens, (time.perf_counter() - started) * 1000.0)
        return result

    def _untimed(self, run: Callable[[], _T]) -> _T:
        """One pass at the configured count, which the thread resolver never times."""
        if self.device.type == "cpu":
            adaptive_threads.CpuTeam.apply(self._cpu_threads)
        return run()

    def _state_once(self) -> models.StateOnceBackbone:
        backbone = self.backbone
        if not getattr(backbone, "state_once", False):
            raise ValueError(
                f"the {self.spec.name} backbone is not state-once "
                f"(attention mode {getattr(backbone, 'layout', 'unknown')!r})"
            )
        return cast(models.StateOnceBackbone, backbone)

    def _media_inputs(
        self, images: ImageInputs, input_ids: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, int], tuple[torch.Tensor, int] | None, int]:
        """A batch's image (and video) features with their token IDs, and the tower's merge size.

        Checks that the placeholders match the features; runs the tower on
        pixel values that come without features.
        """
        tower = self.towers.get(images.tower)
        if tower is None or not hasattr(self.backbone, "embed"):
            raise ValueError(f"the {self.spec.name} backbone reads no images")
        merge = cast(Any, tower).merge
        videos = images.videos
        inputs = [("image", images.token_id, images.grids)]
        if videos is not None:
            inputs.append(("video", videos.token_id, videos.grids))
        for kind, token_id, grids in inputs:
            placeholders = int((input_ids == token_id).sum())
            features = sum(t * h * w for t, h, w in grids) // merge**2
            if placeholders != features:
                raise ValueError(
                    f"{placeholders} {kind} tokens but {features} {kind} features"
                )
        if images.features is not None:
            image_features = images.features.to(self.device)
        elif images.pixel_values is not None:
            pixels = images.pixel_values.to(self.device)
            if images.levels is not None:
                pixels = images.levels.to(self.device)[pixels.int()]
            # The frames of a clip, and several images, attend each to itself in one call where the kernels of a static
            # layout run: a call a frame is most of a clip's launches.
            together = self.spec.static_media and self.static_branches()
            more = {"packed": True} if together else {}
            image_features = tower(pixels, images.grids, **more)
        else:
            raise ValueError("image inputs need pixel values or features")
        video_inputs = (
            (videos.features.to(self.device), videos.token_id)
            if videos is not None
            else None
        )
        return (image_features, images.token_id), video_inputs, merge

    def _forward_rows(self, batch: ForwardBatch) -> ForwardOutput:
        """Each row alone under the backbone's state-once mask (``ForwardBatch.states``)."""
        backbone = self._state_once()
        assert batch.states is not None
        input_ids = batch.input_ids.to(self.device)
        attention_mask = batch.attention_mask.to(self.device)
        padded = any(n != input_ids.shape[1] for n in batch.lengths)
        with torch.inference_mode(), self.autocast():
            if batch.images is not None:
                images, videos, merge = self._media_inputs(
                    batch.images, batch.input_ids
                )
                embeds = backbone.embed(input_ids, images, videos)
                media = batch.images.videos
                positions = rope_index(
                    batch.input_ids.cpu(),
                    batch.attention_mask.cpu(),
                    batch.images.grids,
                    batch.images.token_id,
                    merge,
                    video_grids=media.grids if media is not None else None,
                    video_token_id=media.token_id if media is not None else None,
                ).to(self.device)
            else:
                embeds = backbone.embed(input_ids)
                counted = (attention_mask.cumsum(1) - 1).clamp(min=0)
                positions = counted[None].expand(3, -1, -1)
            hidden = backbone.forward_rows(
                embeds, attention_mask, batch.states, positions, padded
            )
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            gathered = hidden[rows[:, None], batch.gather.to(self.device)]
            queried = hidden[rows, batch.query.to(self.device)]
        return ForwardOutput(gathered=gathered, query=queried)

    def graph_captures(self) -> int:
        """Backbone graphs captured or attempted so far (each such forward runs its body several times)."""
        return sum(
            graphs.stats["captures"] + graphs.stats["failed"]
            for graphs in (
                self.graphs,
                self.branch_graphs,
                self.segment_graphs,
                self.noncausal_graphs,
            )
            if graphs is not None
        )

    def static_branches(self) -> bool:
        """Whether text batches branch in a bucket's static layout: a GPU at half precision with varlen
        attention and FLA's chunk-indexed rule, the kernels a captured layout replays.
        """
        dtype = self.spec.dtype
        half = ("bfloat16", "float16")
        return (
            getattr(self.backbone, "static_layouts", True)
            and self.device.type == "cuda"
            and (
                dtype.autocast in half
                or (dtype.autocast is None and dtype.gpu_weights in half)
            )
            and branch_module.VARLEN is not None
            and self.kernels.has("chunk_gated_delta_rule_static")
        )

    def _segmented_prep(self) -> bool:
        """Whether the fused gated-delta layers read a static layout by segment, so it needs no gap layout."""
        if not self.fast.get("fused_layers") or not self.kernels.has("gdn_prep"):
            return False
        prep = self.kernels.select("gdn_prep")
        return (
            getattr(prep.fn, "segments", None) is not None
            and prep.variant == self.kernels.select("causal_conv1d").variant
        )

    def _rows_branch(self) -> bool:
        """Whether packed text rows can run as a static branched layout: a noncausal backbone that branches."""
        return self.noncausal and hasattr(self.backbone, "forward_branches")

    def _rows_static(self, batch: ForwardBatch) -> ForwardOutput:
        """Packed text rows read at their last tokens, as a joined ``prefix_bidir`` layout of empty blocks:
        each row is a state that attends to itself both ways from a zero state, what ``Packed`` computes,
        but in a bucket's static layout, so the forward replays a graph instead of running eager.
        """
        ids = batch.input_ids.reshape(-1).tolist()
        bounds = itertools.pairwise([0, *itertools.accumulate(batch.lengths)])
        rows = [ids[start:end] for start, end in bounds]
        order = list(range(len(rows)))
        hidden, _ = self._branch_static(
            cast(models.StateOnceBackbone, self.backbone),
            rows,
            [[] for _ in rows],
            order,
            order,
            layout=PREFIX_BIDIR,
        )
        return ForwardOutput(gathered=hidden[:, None], query=hidden)

    def _reads_last(self, batch: ForwardBatch) -> bool:
        """Whether a packed batch reads only each row's last token, once (what ``_rows_static`` returns)."""
        ends = torch.tensor(list(itertools.accumulate(batch.lengths))) - 1
        gather = batch.gather.reshape(len(batch.lengths), -1)
        return (
            gather.shape[1] == 1
            and torch.equal(gather[:, 0].cpu(), ends)
            and torch.equal(batch.query.reshape(-1).cpu(), ends)
        )

    @staticmethod
    def _window(backbone: Any) -> int:
        """The convolution window of the backbone's gated-delta layers; 1 without any."""
        return max(
            (
                layer.linear_attn.conv_kernel_size
                for layer in backbone.layers
                if getattr(layer, "kind", None) == "linear_attention"
            ),
            default=1,
        )

    def _branch_static(
        self,
        backbone: models.StateOnceBackbone,
        states: list[list[int]],
        blocks: list[list[int]],
        owners: list[int],
        order: list[int],
        keep: Sequence[int] = (),
        media: Sequence[ImageInputs | None] = (),
        layout: str | None = None,
    ) -> tuple[torch.Tensor, list[Kept]]:
        """States and blocks in the static layout of their bucket (``static_layout``), the forward
        replayed from the bucket's graph once captured; eager runs compute what a replay computes. With
        ``keep`` (states by index) it returns what they left too, from a graph that computes the same answers.
        States with ``media`` are embedded in front of the forward, which is then given their embeddings.

        Where states and blocks share their mask, a batch whose every state has
        one block runs joined (each state and its block one row), and any other
        attends in one call (``merged``).
        """
        window = self._window(backbone)
        rows_only = layout is not None
        layout = layout or backbone.layout
        recurrence = getattr(backbone, "recurrence", None)
        # Passes over the questions alone need the blocks' rows apart from their states'.
        questions = recurrence is not None and recurrence.questions_only
        one_mask = layout in (PREFIX_BIDIR, CAUSAL) and not questions
        joined = len(blocks) == len(states) and one_mask
        rows = sum(map(len, states)) + sum(map(len, blocks))
        # Past the graphs' token limit a forward keeps the device busy longer than its launches take:
        # eager and unpadded, as the causal rows run.
        graphs = self.branch_graphs
        if graphs is not None and rows > graphs.max_tokens:
            graphs = None
        shown: list[tuple[torch.Tensor, int]] = []
        places: list[tuple[Any, int]] | None = None
        if any(inputs is not None for inputs in media):
            places = []
            for tokens, inputs in zip(states, media, strict=True):
                if inputs is None:
                    text = np.broadcast_to(np.arange(len(tokens)), (3, len(tokens)))
                    places.append((text, len(tokens)))
                    continue
                with torch.inference_mode(), self.autocast():
                    place, start, features = self._placed(backbone, tokens, inputs)
                places.append((place.numpy(), start))
                shown += features
        shape, values = static_layout(
            states,
            blocks,
            owners,
            window,
            joined=joined,
            gaps=not self._segmented_prep(),
            exact=graphs is None,
            merged=one_mask,
            questions=questions,
            places=places,
        )
        # A forward that may yield between layers runs eagerly, since a replay cannot stop
        # (``scheduler.yielding``), on the bucket's layout, so it answers as the replay would;
        # but where captures take FlashInfer's NVFP4 product, which rounds otherwise than the
        # eager one (a last layer of few readout rows takes it too), a forward the graphs
        # cover keeps its graph and does not pause.
        flashinfer = "graphs" in self.fast.get("nvfp4_product", {})
        pausing = yielding.active() and (
            graphs is None or not flashinfer or shape.rows > graphs.max_tokens
        )
        if pausing:
            graphs = None
        # The readout rows in the batch's order, so the forward's output needs no reordering.
        last = values["last"][:]
        for index, position in enumerate(order):
            last[position] = values["last"][index]
        values["last"] = last
        ints32, ints64 = pack_layout(shape, values)
        given = [ints32.to(self.device), ints64.to(self.device)]
        starts, taken = values["cu_states"], None
        if keep:
            lengths = [len(tokens) for tokens in states]
            taken, picks = keep_layout(
                shape, starts, lengths, [len(b) for b in blocks], owners, keep
            )
            given.append(torch.from_numpy(picks).to(self.device))

        def forward(
            flat32: torch.Tensor, flat64: torch.Tensor, *rest: torch.Tensor
        ) -> tuple[torch.Tensor, dict[Any, Store]]:
            more = list(rest)
            view = StaticBranches(shape, layout, flat32, flat64, values)
            view.noncausal_rows = rows_only
            keeper = None if taken is None else StaticKeeper(shape, taken, more.pop(0))
            embeds = more[0] if more else backbone.embed(view.ids[None])
            positions = view.positions.expand(3, -1)
            run = _forward_branches(backbone, keeper)
            hidden = run(embeds, positions, view, view.last)[0]
            return hidden, {} if keeper is None else keeper.stores

        with torch.inference_mode(), self.autocast():
            if places is not None:
                shows = [
                    (start, len(tokens))
                    for start, tokens, entry in zip(starts, states, media, strict=False)
                    if entry is not None
                ]
                given.append(self._pictured(backbone, values["ids"], shows, shown))
            if graphs is not None:
                with yielding.suspended():
                    out, stores = graphs.run(
                        ("branch", shape, taken), tuple(given), forward, shape.rows
                    )
            else:
                out, stores = forward(*given)
            kept = copied(
                stores,
                [(starts[i], starts[i] + len(states[i])) for i in keep],
                [places[i][1] if places else len(states[i]) for i in keep],
            )
            # A replay rewrites the graph's output buffers, so what outlives this forward is copied out.
            return out[: len(blocks)].clone(), kept

    def branch(self, batch: BranchBatch) -> torch.Tensor:
        """Each state once and every block branched from it, in one packed row (``models/branch.py``).

        The blocks are laid out grouped by their state, the order the layout
        needs, and their hidden states come back in the batch's order.
        """
        return self._branch(batch).blocks

    def branch_reads(self, batch: BranchBatch) -> BranchReads:
        """``branch`` with the batch's branch adapters routed (``models/branch_lora.py``) and its states'
        ``state_reads`` positions read too. A state that no block continues is not encoded: its reads are None.
        """
        return self._branch(batch)

    @property
    def supports_segments(self) -> bool:
        return bool(
            getattr(self.backbone, "state_once", False)
            # Segments read a state in both directions (``models/segments.py``).
            and getattr(self.backbone, "layout", None) == PREFIX_BIDIR
            and hasattr(self.backbone, "forward_level")
            and getattr(self.backbone, "split", None) is None
        )

    def segments(self, batch: SegmentBatch) -> list[torch.Tensor]:
        """The batch's segments, each adapter on its own segments' rows; a root whose key names a kept state takes no
        rows. In one forward of a static layout where the tree is shallow (``models/static_segments.py``), else level
        by level (``models/segments.py``)."""
        if not self.supports_segments:
            raise ValueError(f"the {self.spec.name} backbone runs no segments")
        count = len(batch.ids)
        if len(batch.parents) != count or len(batch.reads) != count:
            raise ValueError("every segment needs a parent or None, and its reads")
        keys = batch.keys if batch.keys is not None else [None] * count
        if len(keys) != count:
            raise ValueError("a batch of segments keeps one key or None per segment")
        for index, (parent, key) in enumerate(zip(batch.parents, keys, strict=True)):
            if parent is not None and not 0 <= parent < index:
                raise ValueError("a segment's parent comes before it")
            if parent is not None and key is not None:
                raise ValueError("only a root is kept")
        return self._sparing(lambda: self._segments(batch))

    def _segments(self, batch: SegmentBatch) -> list[torch.Tensor]:
        held = self._held(batch.keys, len(batch.ids))
        first = self._read_first(batch, held)
        if first is None:
            return self._segments_by_level(batch, held)
        out: dict[int, torch.Tensor | None] = {
            i: part.reads for i, part in held.items()
        }
        if first:
            found, kept = self._segments_at_once(batch, held, first, [], keep=first)
            out |= found
            held = held | kept
            for index, part in kept.items():
                if batch.keys and batch.keys[index] is not None:
                    read = found[index].clone()
                    self._keep(batch.keys[index], replace(part, reads=read))
        rest = [index for index in range(len(batch.ids)) if index not in held]
        front = [i for i in rest if (p := batch.parents[i]) is None or p in held]
        if rest:
            back = [index for index in rest if batch.parents[index] in set(front)]
            out |= self._segments_at_once(batch, held, front, back)[0]
        return [cast(torch.Tensor, out[index]) for index in range(len(batch.ids))]

    def _read_first(
        self, batch: SegmentBatch, held: Mapping[int, Kept]
    ) -> list[int] | None:
        """Which states a forward of their own reads before one forward runs all the rest (``models/static_segments.py``):
        those whose tree is deeper than two and those a later batch needs too, usually none. None where the levels
        run one at a time instead: a deeper tree still, an adapter that starts at a later layer, a loop over the
        question rows alone.
        """
        recurrence = getattr(self.backbone, "recurrence", None)
        if not self.static_trees or (
            recurrence is not None and recurrence.questions_only
        ):
            return None
        depth: dict[int, int] = {}
        root: dict[int, int] = {}
        first: set[int] = set()
        for index, parent in enumerate(batch.parents):
            if index in held:
                continue
            adapter = batch.adapters[index] if batch.adapters else None
            if adapter is not None and adapter[1]:
                return None
            behind = parent is not None and parent not in held
            depth[index] = depth[cast(int, parent)] + 1 if behind else 0
            root[index] = root[cast(int, parent)] if behind else index
            if batch.keys and batch.keys[index] is not None:
                first.add(index)
            if depth[index] > 1:
                first.add(root[index])
        if any(batch.parents[index] is not None for index in first):
            return None
        # Behind the states read first, every segment stands one less deep.
        left = [d - (root[index] in first) for index, d in depth.items()]
        return sorted(first) if max(left, default=0) <= 1 else None

    @cached_property
    def static_trees(self) -> bool:
        """Whether trees of segments run in the static layout: where branched forwards do, and in FP32 on the same
        kernels, whose attention then runs a segment at a time."""
        return self.supports_segments and (
            self.static_branches()
            or (
                self.device.type == "cuda"
                and self.kernels.has("chunk_gated_delta_rule_static")
                and next(self.backbone.parameters()).dtype == torch.float32
            )
        )

    def _segments_at_once(
        self,
        batch: SegmentBatch,
        held: Mapping[int, Kept],
        front: list[int],
        back: list[int],
        keep: Sequence[int] = (),
    ) -> tuple[dict[int, torch.Tensor], dict[int, Kept]]:
        """The reads of the segments ``front``, behind what is ``held`` or behind nothing, and ``back``, behind these, from
        one forward: replayed from the shape's graph once captured, eager else, on the same layout. ``keep`` names
        roots of ``front``, with no ``back``, whose states are returned too."""
        backbone = cast(Qwen3_5Backbone, self.adapted or self.backbone)
        kept = list(held.values())
        number = {index: place for place, index in enumerate(held)}
        number |= {index: place for place, index in enumerate(front)}
        starts = {index: part.after[0] for index, part in held.items()}
        shown: list[tuple[torch.Tensor, int]] = []
        parts: dict[int, Segment] = {}
        for index in (*front, *back):
            ids, parent = batch.ids[index], batch.parents[index]
            shows = batch.media[index] if batch.media else None
            if parent is None and shows is not None:
                with torch.inference_mode(), self.autocast():
                    place, starts[index], features = self._placed(backbone, ids, shows)
                shown += features
                positions = place.numpy()
            else:
                first = 0 if parent is None else starts[parent]
                starts[index] = first + len(ids)
                positions = np.broadcast_to(
                    np.arange(first, starts[index]), (3, len(ids))
                )
            adapter = batch.adapters[index] if batch.adapters else None
            if adapter is not None and adapter[0] not in self.branch_adapters:
                raise ValueError(f"the model has no branch adapter {adapter[0]!r}")
            parts[index] = Segment(
                ids,
                None if parent is None else number[parent],
                positions,
                self._within(batch.reads[index], len(ids)),
                None if adapter is None else adapter[0],
            )
        rows = sum(len(part.ids) for part in parts.values())
        half, graphs = self.static_branches(), self.segment_graphs
        if not half or (graphs is not None and rows > graphs.max_tokens):
            graphs = None
        shape, values = segment_layout(
            [parts[index] for index in front],
            [parts[index] for index in back],
            kept,
            self._window(backbone),
            {name: slot for slot, name in enumerate(sorted(self.branch_adapters))},
            gaps=not (half and self._segmented_prep()),
            exact=graphs is None,
            embedded=bool(shown),
        )
        # As a branched forward (``_branch_static``): one that may yield between layers runs eagerly.
        if yielding.active():
            graphs = None
        ints32, ints64 = pack_layout(shape, values)
        passes, full, copies = Memories.copies(kept, shape) if kept else ([], [], ())
        lengths, taken = [len(batch.ids[index]) for index in front], None
        slots = [number[index] for index in keep]
        with torch.inference_mode(), self.autocast():
            inputs: list[Any] = [ints32.to(self.device), ints64.to(self.device)]
            if shown:
                ends = values["cu_states"]
                spans = [
                    (ends[slot], len(batch.ids[index]))
                    for slot, index in enumerate(front)
                    if batch.media and batch.media[index] is not None
                ]
                inputs.append(self._pictured(backbone, values["ids"], spans, shown))
            if keep:
                taken, picks = keep_roots(shape, values["cu_states"], lengths, slots)
                inputs.append(torch.from_numpy(picks).to(self.device))
            inputs += copies

            def forward(
                flat32: torch.Tensor, flat64: torch.Tensor, *rest: torch.Tensor
            ) -> tuple[torch.Tensor, dict[Any, Store]]:
                more = list(rest)
                embeds = more.pop(0) if shown else None
                keeper = (
                    None if taken is None else StaticKeeper(shape, taken, more.pop(0))
                )
                memories = Memories(passes, full, more) if kept else None
                view = StaticSegments(shape, flat32, flat64, values, memories)
                if embeds is None:
                    embeds = backbone.embed(view.ids[None])
                with self.route.fixed(view.routes):
                    hidden = backbone.forward_branches(
                        embeds, view.positions, view, view.last, keeper
                    )[0]
                return hidden, {} if keeper is None else keeper.stores

            if graphs is not None:
                with yielding.suspended():
                    hidden, stores = graphs.run(
                        ("segments", shape, taken), tuple(inputs), forward, shape.rows
                    )
            else:
                hidden, stores = forward(*map(fast.fresh, inputs))
            sizes = [len(part.reads) for part in parts.values()]
            # A replay rewrites the graph's output buffers, so what outlives this forward is copied out.
            found = torch.split(hidden[: sum(sizes)].clone(), sizes)
            begin = values["cu_states"]
            states = copied(
                stores,
                [(begin[slot], begin[slot] + lengths[slot]) for slot in slots],
                [starts[index] for index in keep],
            )
        return dict(zip(parts, found, strict=True)), dict(
            zip(keep, states, strict=True)
        )

    def _pictured(
        self,
        backbone: Any,
        ids: Any,
        shows: Sequence[tuple[int, int]],
        shown: Sequence[tuple[torch.Tensor, int]],
    ) -> torch.Tensor:
        """The embeddings of a static layout's rows ``ids``, media features at the placeholders of the states that carry
        them: ``shows`` holds where each such state starts and its tokens, in the order of the features ``shown``.
        """
        where = torch.zeros(len(ids), dtype=torch.bool)
        for start, length in shows:
            where[start : start + length] = True
        embeds: torch.Tensor = backbone.embed(
            torch.from_numpy(np.asarray(ids))[None].to(self.device),
            *by_placeholder(shown),
            where[None].to(self.device),
        )
        return embeds

    def _segments_by_level(
        self, batch: SegmentBatch, held: Mapping[int, Kept]
    ) -> list[torch.Tensor]:
        """``_segments`` level by level: roots first, then every segment one deeper than its parent, all of a level in
        one packed row."""
        backbone = cast(Qwen3_5Backbone, self.adapted or self.backbone)
        count = len(batch.ids)
        media = batch.media or [None] * count
        keys = batch.keys or [None] * count
        kept = Kept.joined(list(held.values())) if held else Kept()
        place = {index: number for number, index in enumerate(held)}
        out: list[torch.Tensor | None] = [
            held[index].reads if index in held else None for index in range(count)
        ]
        needed = {parent for parent in batch.parents if parent is not None}
        needed |= {index for index, key in enumerate(keys) if key is not None}
        depths: list[int] = []
        for parent in batch.parents:
            depths.append(0 if parent is None else depths[parent] + 1)
        with torch.inference_mode(), self.autocast():
            for depth in range(max(depths) + 1):
                members = [
                    i for i in range(count) if depths[i] == depth and i not in held
                ]
                if not members:
                    continue
                ids = [batch.ids[i] for i in members]
                parents = [
                    place[p] for i in members if (p := batch.parents[i]) is not None
                ]
                if depth == 0:
                    embeds, positions, after = self._embedded(
                        backbone, ids, [media[i] for i in members], [], []
                    )
                else:
                    embeds, positions, _ = self._embedded(
                        backbone, [], [], ids, parents, kept.after
                    )
                    after = [
                        kept.after[p] + len(tokens)
                        for p, tokens in zip(parents, ids, strict=True)
                    ]
                level = Level(
                    kept,
                    [len(tokens) for tokens in ids],
                    parents if depth else None,
                    [i in needed for i in members],
                    after,
                    self.device,
                )
                wanted = [
                    level.cu_blocks_host[slot] + position
                    for slot, i in enumerate(members)
                    for position in self._within(batch.reads[i], len(ids[slot]))
                ]
                rows, forks = self._level_routes(batch, members, level)
                with self.route.on(rows, level.total, forks):
                    hidden, longer = backbone.forward_level(
                        embeds,
                        positions,
                        level,
                        kept,
                        torch.tensor(wanted, dtype=torch.long, device=self.device),
                    )
                sizes = [len(batch.reads[i]) for i in members]
                for i, part in zip(members, torch.split(hidden, sizes), strict=True):
                    out[i] = part
                for number, slot in enumerate(level.continued, len(kept.rows)):
                    place[members[slot]] = number
                kept = longer
                for i in members:
                    if keys[i] is not None:
                        read = cast(torch.Tensor, out[i]).clone()
                        self._keep(keys[i], kept.root(place[i], read))
        return cast(list[torch.Tensor], out)

    def _held(
        self, keys: Sequence[Hashable | None] | None, count: int
    ) -> dict[int, Any]:
        """The states kept under a batch's ``keys`` (one or None per state), by their place in the batch."""
        if keys is None:
            return {}
        if len(keys) != count:
            raise ValueError("a branched batch keeps one key or None per state")
        if self.contexts is None:
            self.contexts = Contexts(byte_limit(self.device))
        return {
            index: context
            for index, key in enumerate(keys)
            if key is not None and (context := self.contexts.get(key)) is not None
        }

    def release(self, keys: Sequence[Hashable]) -> None:
        if self.contexts is not None:
            for key in keys:
                self.contexts.drop(key)

    def _keep(self, key: Hashable | None, kept: Kept) -> None:
        """Hold a state under ``key``."""
        assert self.contexts is not None and key is not None
        self.contexts.put(key, kept)

    def _sparing(self, run: Callable[[], _T]) -> _T:
        """``run()``, and again without the kept states where the device runs out of memory: they are a cache, and
        their memory goes to the forward first."""
        try:
            return run()
        except torch.OutOfMemoryError:
            # The second run is outside the handler, whose traceback holds the failed forward's tensors.
            if not self.contexts:
                raise
        self.contexts.clear()
        torch.cuda.empty_cache()
        return run()

    @staticmethod
    def _within(positions: Sequence[int], length: int) -> Sequence[int]:
        if not all(0 <= position < length for position in positions):
            raise ValueError(f"a segment of {length} tokens is read outside of it")
        return positions

    def _level_routes(
        self, batch: SegmentBatch, members: Sequence[int], level: Level
    ) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, int]]]:
        """The rows of a level each adapter acts on, from the first layer or, with its layer, from a later one."""
        parts: dict[tuple[str, int], list[torch.Tensor]] = {}
        for slot, index in enumerate(members):
            adapter = batch.adapters[index] if batch.adapters else None
            if adapter is not None:
                span = torch.arange(*level.cu_blocks_host[slot : slot + 2])
                parts.setdefault((adapter[0], int(adapter[1])), []).append(span)
        names = [name for name, _ in parts]
        unknown = sorted(set(names) - set(self.branch_adapters))
        if unknown:
            raise ValueError(f"the model has no branch adapter {unknown[0]!r}")
        if len(set(names)) != len(names):
            raise ValueError("one adapter starts at two layers in one level")
        rows = {
            name: torch.cat(p).to(self.device)
            for (name, first), p in parts.items()
            if first == 0
        }
        forks = {
            name: (torch.cat(p).to(self.device), first)
            for (name, first), p in parts.items()
            if first
        }
        return rows, forks

    def _routes(
        self, batch: BranchBatch, layout: Branches, used: list[int], order: list[int]
    ) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, int]]]:
        """Each routed branch adapter's packed rows, and each forked one's rows with its states' from its layer up."""
        parts: dict[str, list[torch.Tensor]] = {}
        if batch.adapters is not None:
            if len(batch.adapters) != len(batch.blocks):
                raise ValueError(
                    "a branched batch routes one adapter or None per block"
                )
            base = layout.state_tokens
            ends = layout.cu_blocks_host
            for slot, index in enumerate(order):
                name = batch.adapters[index]
                if name is not None:
                    parts.setdefault(name, []).append(
                        torch.arange(base + ends[slot], base + ends[slot + 1])
                    )
        forked: dict[str, list[torch.Tensor]] = {}
        first: dict[str, int] = {}
        if batch.forks is not None:
            if len(batch.forks) != len(batch.states):
                raise ValueError("a branched batch forks one adapter or None per state")
            ends = layout.cu_states_host
            for slot, state in enumerate(used):
                fork = batch.forks[state]
                if fork is None:
                    continue
                name, layer = fork
                if first.setdefault(name, int(layer)) != int(layer):
                    raise ValueError(
                        f"branch adapter {name!r} forks two states from different layers"
                    )
                forked.setdefault(name, []).append(
                    torch.arange(ends[slot], ends[slot + 1])
                )
        unknown = sorted((set(parts) | set(forked)) - set(self.branch_adapters))
        if unknown:
            raise ValueError(f"the model has no branch adapter {unknown[0]!r}")
        rows = {name: torch.cat(p).to(self.device) for name, p in parts.items()}
        forks = {
            name: (torch.cat([*parts.get(name, []), *p]).to(self.device), first[name])
            for name, p in forked.items()
        }
        return rows, forks

    def _branch(self, batch: BranchBatch) -> BranchReads:
        backbone = self._state_once()
        if not batch.blocks or len(batch.owners) != len(batch.blocks):
            raise ValueError("a branched batch needs one state per block")
        if batch.state_reads is not None and len(batch.state_reads) != len(
            batch.states
        ):
            raise ValueError(
                "a branched batch reads one position list or None per state"
            )
        used = sorted(set(batch.owners))
        if getattr(backbone, "keeps_contexts", False):
            return self._sparing(lambda: self._branch_kept(backbone, batch, used))
        return self._sparing(lambda: self._branch_rows(backbone, batch, used))

    def _branch_rows(
        self, backbone: models.StateOnceBackbone, batch: BranchBatch, used: list[int]
    ) -> BranchReads:
        """``_branch`` on a backbone that lays every state's rows out in front of its blocks'. The blocks of a kept
        state run behind it as segments instead (``models/segments.py``), on a backbone that has those.
        """
        named: Sequence[Hashable | None] = [None] * len(batch.states)
        if self.supports_segments and batch.keys is not None:
            held = self._held(batch.keys, len(batch.states))
            if any(state in held for state in used):
                return self._branch_behind(batch, held)
            named = batch.keys
        renumber = {state: index for index, state in enumerate(used)}
        states = [batch.states[state] for state in used]
        media = [
            (batch.media[state] if batch.media is not None else None) for state in used
        ]
        order = sorted(
            range(len(batch.blocks)), key=lambda i: renumber[batch.owners[i]]
        )
        blocks = [batch.blocks[i] for i in order]
        owners = [renumber[batch.owners[i]] for i in order]
        readouts = (
            [batch.readouts[i] for i in order] if batch.readouts is not None else None
        )
        reads: list[torch.Tensor | None] = [None] * len(batch.states)
        plain = (
            batch.adapters is None and batch.forks is None and batch.state_reads is None
        )
        if not plain and self.adapted is not None:
            backbone = cast(models.StateOnceBackbone, self.adapted)
        keep = [slot for slot, state in enumerate(used) if named[state] is not None]

        def hold(kept: Sequence[Kept], hidden: torch.Tensor) -> None:
            """Keep the named states, each with its reads, or none of ``hidden``'s rows."""
            for part, slot in zip(kept, keep, strict=True):
                found = reads[used[slot]]
                read = hidden.flatten(0, -2)[:0] if found is None else found
                self._keep(named[used[slot]], replace(part, reads=read.clone()))

        if (
            self.static_branches()
            and (self.spec.static_media or all(entry is None for entry in media))
            and readouts is None
            and plain
        ):
            hidden, kept = self._branch_static(
                backbone, states, blocks, owners, order, keep, media
            )
            hold(kept, hidden)
            return BranchReads(hidden, reads)
        with torch.inference_mode(), self.autocast():
            embeds, positions, starts = self._embedded(
                backbone, states, media, blocks, owners
            )
            layout = Branches(
                [len(tokens) for tokens in states],
                [len(tokens) for tokens in blocks],
                owners,
                backbone.layout,
                self.device,
            )
            layout.question_pass = partial(self.route.after, layout.state_tokens)
            rows, forks = self._routes(batch, layout, used, order)
            keeper = None
            if keep:
                bounds = layout.cu_states_host
                keeper = Keeper(
                    [(bounds[slot], bounds[slot + 1]) for slot in keep],
                    [owners.index(slot) for slot in keep],
                    [starts[slot] for slot in keep],
                    self.device,
                )
            with self.route.on(rows, layout.total, forks):
                hidden = _forward_branches(backbone, keeper)(embeds, positions, layout)
            for slot, state in enumerate(used):
                wanted = batch.state_reads[state] if batch.state_reads else None
                if not wanted:
                    continue
                if not all(0 <= p < len(states[slot]) for p in wanted):
                    raise ValueError(
                        f"state {state} reads positions outside its {len(states[slot])} tokens"
                    )
                start = layout.cu_states_host[slot]
                reads[state] = hidden[
                    0, torch.tensor([start + p for p in wanted], device=hidden.device)
                ]
            if keeper is not None:
                hold([keeper.kept.root(k) for k in range(len(keep))], hidden)
            if readouts is not None:
                # Each block's readouts (offsets back from its last token), returned in the batch's block order.
                ends = torch.as_tensor(layout.last, device=hidden.device).tolist()
                picked = [
                    [ends[slot] - offset for offset in readouts[slot]]
                    for slot in range(len(blocks))
                ]
                by_batch: list[list[int]] = [[] for _ in blocks]
                for slot, index in enumerate(order):
                    by_batch[index] = picked[slot]
                flat = [position for positions in by_batch for position in positions]
                return BranchReads(
                    hidden[0, torch.tensor(flat, device=hidden.device)], reads
                )
            last = hidden[0, layout.last]
            restored = torch.empty_like(last)
            restored[torch.tensor(order, device=last.device)] = last
        return BranchReads(restored, reads)

    def _branch_behind(
        self, batch: BranchBatch, held: Mapping[int, Any]
    ) -> BranchReads:
        """``_branch_rows`` where the states ``held`` are kept: their blocks as segments behind them, every other
        state and block in a forward of its own."""
        behind = [i for i, owner in enumerate(batch.owners) if owner in held]
        apart = [i for i, owner in enumerate(batch.owners) if owner not in held]
        offsets = batch.readouts or [(0,)] * len(batch.blocks)
        roots = sorted({batch.owners[i] for i in behind})
        place = {state: number for number, state in enumerate(roots)}
        none: list[Any] = [None] * len(roots)
        names = [batch.adapters[i] if batch.adapters else None for i in behind]
        rows = self._segments(
            SegmentBatch(
                [batch.states[state] for state in roots]
                + [batch.blocks[i] for i in behind],
                none + [place[batch.owners[i]] for i in behind],
                [()] * len(roots)
                + [
                    tuple(len(batch.blocks[i]) - 1 - offset for offset in offsets[i])
                    for i in behind
                ],
                none + [None if name is None else (name, 0) for name in names],
                keys=[batch.keys[state] if batch.keys else None for state in roots]
                + [None] * len(behind),
            )
        )
        found = dict(zip(behind, rows[len(roots) :], strict=True))
        reads: list[torch.Tensor | None] = [None] * len(batch.states)
        if apart:
            rest = self._branch(
                replace(
                    batch,
                    blocks=[batch.blocks[i] for i in apart],
                    owners=[batch.owners[i] for i in apart],
                    readouts=batch.readouts and [batch.readouts[i] for i in apart],
                    adapters=batch.adapters and [batch.adapters[i] for i in apart],
                )
            )
            reads = rest.states
            sizes = [len(offsets[i]) for i in apart]
            found.update(zip(apart, torch.split(rest.blocks, sizes), strict=True))
        for state in roots:
            if batch.state_reads and batch.state_reads[state]:
                reads[state] = held[state].reads
        return BranchReads(torch.cat([found[i] for i in range(len(found))]), reads)

    def _embedded(
        self,
        backbone: models.StateOnceBackbone,
        states: list[list[int]],
        media: list[ImageInputs | None],
        blocks: list[list[int]],
        owners: list[int],
        kept: Sequence[int] = (),
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """A packed row's embeddings, media features at their placeholders, its positions ``[3, T]``, and where each
        state's blocks start. ``kept``: where those of the kept states do, which ``owners`` numbers first.
        """
        ids = torch.from_numpy(
            np.fromiter(
                itertools.chain.from_iterable((*states, *blocks)), dtype=np.int64
            )
        )
        # Placeholders count only inside the states that carry media.
        where = None
        if any(inputs is not None for inputs in media):
            where = torch.zeros(len(ids), dtype=torch.bool)
            offset = 0
            for tokens, inputs in zip(states, media, strict=True):
                if inputs is not None:
                    where[offset : offset + len(tokens)] = True
                offset += len(tokens)
        positions: list[torch.Tensor] = []
        starts = list(kept)
        shown: list[tuple[torch.Tensor, int]] = []
        for tokens, inputs in zip(states, media, strict=True):
            if inputs is None:
                positions.append(torch.arange(len(tokens)).expand(3, -1))
                starts.append(len(tokens))
                continue
            place, start, features = self._placed(backbone, tokens, inputs)
            shown += features
            positions.append(place)
            starts.append(start)
        sizes = np.fromiter(map(len, blocks), dtype=np.int64, count=len(blocks))
        first = np.asarray([starts[owner] for owner in owners], dtype=np.int64)
        # Each block counts on from its state: a running count, less where the block starts in it.
        begins = np.cumsum(sizes) - sizes
        after = np.arange(int(sizes.sum())) + np.repeat(first - begins, sizes)
        positions.append(torch.from_numpy(after).expand(3, -1))
        embeds = backbone.embed(
            ids[None].to(self.device),
            *by_placeholder(shown),
            where[None].to(self.device) if where is not None else None,
        )
        return embeds, torch.cat(positions, dim=1).to(self.device), starts

    def _placed(
        self, backbone: Any, tokens: list[int], inputs: ImageInputs
    ) -> tuple[torch.Tensor, int, list[tuple[torch.Tensor, int]]]:
        """A state with media: its positions ``[3, tokens]``, where what continues from it starts, and its images'
        (then its videos') features with their placeholder token."""
        state_ids = torch.tensor(tokens, dtype=torch.long)
        images, videos, merge = self._media_inputs(inputs, state_ids)
        shown = [images] if videos is None else [images, videos]
        if not getattr(backbone, "mrope", True):
            # A backbone with one position axis reads a state's media tokens in order.
            return torch.arange(len(tokens)).expand(3, -1), len(tokens), shown
        place = rope_index(
            state_ids[None],
            torch.ones((1, len(tokens)), dtype=torch.long),
            inputs.grids,
            inputs.token_id,
            merge,
            video_grids=inputs.videos.grids if inputs.videos else None,
            video_token_id=inputs.videos.token_id if inputs.videos else None,
        )[:, 0]
        # A state ends in text, so its next position follows its last token's.
        return place, int(place[0, -1]) + 1, shown

    def _branch_kept(
        self, backbone: Any, batch: BranchBatch, used: list[int]
    ) -> BranchReads:
        """``_branch`` on a backbone that continues kept states (``BranchBatch.keys``) and reads chosen rows only.

        A state whose key an earlier batch kept takes no rows: its blocks
        branch from the kept keys and values, and its reads are the kept ones.
        """
        named = batch.keys if batch.keys is not None else [None] * len(batch.states)
        held = self._held(batch.keys, len(batch.states))
        found = {state: held[state] for state in used if state in held}
        fresh = [state for state in used if state not in found]
        renumber = {state: index for index, state in enumerate([*found, *fresh])}
        order = sorted(
            range(len(batch.blocks)), key=lambda i: renumber[batch.owners[i]]
        )
        blocks = [batch.blocks[i] for i in order]
        owners = [renumber[batch.owners[i]] for i in order]
        states = [batch.states[state] for state in fresh]
        media = [(batch.media[s] if batch.media is not None else None) for s in fresh]
        contexts = list(found.values())
        with torch.inference_mode(), self.autocast():
            embeds, positions, starts = self._embedded(
                backbone,
                states,
                media,
                blocks,
                owners,
                [context.start for context in contexts],
            )
            layout = Branches(
                [len(tokens) for tokens in states],
                [len(tokens) for tokens in blocks],
                owners,
                backbone.layout,
                self.device,
                [context.tokens for context in contexts],
            )
            # The rows read: every block's readouts in the batch's block order, then the states' own.
            ends = layout.cu_blocks_host
            slots = {index: slot for slot, index in enumerate(order)}
            read = [
                layout.state_tokens + ends[slots[index] + 1] - 1 - offset
                for index in range(len(blocks))
                for offset in (batch.readouts[index] if batch.readouts else (0,))
            ]
            block_reads = len(read)
            wanted = [
                (batch.state_reads[s] if batch.state_reads else None) or ()
                for s in fresh
            ]
            for slot, places in enumerate(wanted):
                if not all(0 <= p < len(states[slot]) for p in places):
                    raise ValueError(
                        f"state {fresh[slot]} reads positions outside its {len(states[slot])} tokens"
                    )
                read += [layout.cu_states_host[slot] + p for p in places]
            keep = [
                (
                    backbone.new_context(
                        len(states[slot]), starts[len(contexts) + slot], embeds.dtype
                    )
                    if named[state] is not None
                    else None
                )
                for slot, state in enumerate(fresh)
            ]
            rows, forks = self._routes(batch, layout, fresh, order)
            with self.route.on(rows, layout.total, forks):
                hidden = backbone.forward_branches(
                    embeds,
                    positions,
                    layout,
                    torch.tensor(read, dtype=torch.long),
                    contexts,
                    keep,
                )[0]
            reads: list[torch.Tensor | None] = [None] * len(batch.states)
            offset = block_reads
            for slot, state in enumerate(fresh):
                if wanted[slot]:
                    reads[state] = hidden[offset : offset + len(wanted[slot])]
                    offset += len(wanted[slot])
                context = keep[slot]
                if context is not None and self.contexts is not None:
                    context.reads = reads[state]
                    self.contexts.put(named[state], context)
            for state, context in found.items():
                reads[state] = context.reads
        return BranchReads(hidden[:block_reads], reads)

    @property
    def supports_packed(self) -> bool:
        return self.packed_reason is None

    @property
    def keeps_contexts(self) -> bool:
        return self.supports_segments or bool(
            getattr(self.backbone, "keeps_contexts", False)
        )

    def forward(self, batch: ForwardBatch) -> ForwardOutput:
        adapter = batch.adapter
        padded_text = not (
            batch.shared_prefix or batch.packed or batch.images is not None
        )
        if adapter is not None:
            if adapter.per_row is not None and adapter.name is not None:
                raise ValueError(
                    "an adapter gate takes either name or per_row, not both"
                )
            if adapter.per_row is not None:
                for row_adapter in adapter.per_row:
                    if row_adapter is not None and row_adapter not in self.gated:
                        raise ValueError(
                            f"the model has no gated adapter {row_adapter!r}"
                        )
            elif adapter.name is not None and adapter.name not in self.gated:
                raise ValueError(f"the model has no gated adapter {adapter.name!r}")
            if not padded_text:
                raise ValueError("an adapter gate runs padded text rows only")
        if batch.noncausal and not (padded_text and batch.states is None):
            raise ValueError("a noncausal forward runs padded text rows only")

        def run() -> ForwardOutput:
            with self.gate.on(adapter):
                return self._forward(batch)

        tokens = batch.input_ids.numel()
        if self.lm_head is None:
            return self._with_threads(tokens, run)
        with self._backbone_lock:
            return self._with_threads(tokens, run)

    def generate(
        self,
        input_ids: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        eos_token_id: int | None,
        pad_token_id: int,
    ) -> list[list[int]]:
        """Greedy tokens from the LM head, every adapter off, causal even on a noncausal backbone."""
        weight = self.lm_head
        backbone = self.backbone
        if weight is None or not isinstance(backbone, Qwen3_5Backbone):
            raise NotImplementedError(
                f"{self.spec.name} has no Qwen3.5 generation path"
            )
        ids, mask = pad_batch(input_ids, pad_token_id, self.device)

        def run() -> list[list[int]]:
            # Greedy label-definition generation runs only once per unseen open
            # span label and is cached; disable approximate slots so an
            # approximate kernel tie-break cannot alter generated prompt text,
            # while leaving exact=True accelerator slots (e.g. CUDA FLA) intact.
            kernels = getattr(self, "kernels", None)
            prev_approx = kernels.allow_approximate if kernels is not None else False
            if kernels is not None:
                kernels.allow_approximate = False
            try:
                with self.gate.on(None), torch.inference_mode(), self.autocast():
                    return greedy(
                        backbone,
                        weight,
                        ids,
                        mask,
                        max_new_tokens,
                        eos_token_id,
                        pad_token_id,
                    )
            finally:
                if kernels is not None:
                    kernels.allow_approximate = prev_approx

        # Decoding is not a forward: the thread resolver does not time it.
        with self._backbone_lock:
            return self._untimed(run)

    def _forward(self, batch: ForwardBatch) -> ForwardOutput:
        if batch.shared_prefix:
            return self._forward_tree(batch)
        if batch.packed:
            return self._forward_packed(batch)
        if batch.states is not None:
            return self._forward_rows(batch)
        input_ids = batch.input_ids.to(self.device)
        attention_mask = batch.attention_mask.to(self.device)
        gather = batch.gather.to(self.device)
        query = batch.query.to(self.device)
        padded = any(n != input_ids.shape[1] for n in batch.lengths)
        with torch.inference_mode(), self.autocast():
            if batch.images is not None:
                hidden = self._forward_images(batch, input_ids, attention_mask, padded)
            elif batch.noncausal and self.noncausal_graphs is not None:
                hidden = self.noncausal_graphs(input_ids, attention_mask, batch.lengths)
            elif batch.noncausal and not self.noncausal:
                # A noncausal request on another layout runs eager: the graphs and fast masks hold the model's own.
                hidden = self._forward_noncausal(input_ids, attention_mask, padded)
            elif self.graphs is not None:
                hidden = self.graphs(input_ids, attention_mask, batch.lengths)
            elif self.stage_graphs is not None:
                hidden = self.stage_graphs(input_ids, attention_mask, batch.lengths)
            elif self.masks is not None:
                hidden = self.backbone(
                    input_ids,
                    attention_mask,
                    masks=self.masks.build(attention_mask, padded),
                )
            elif self.noncausal:
                hidden = self._forward_noncausal(input_ids, attention_mask, padded)
            else:
                hidden = self.backbone(input_ids, attention_mask)
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            gathered = hidden[rows[:, None], gather]
            queried = hidden[rows, query]
        return ForwardOutput(gathered=gathered, query=queried)

    def _forward_noncausal(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, padded: bool
    ) -> torch.Tensor:
        """The backbone under the noncausal full-attention mask (eager)."""
        full, linear = noncausal_masks(attention_mask, padded, self.unmasked_above)
        hidden: torch.Tensor = self.backbone(
            input_ids, attention_mask, masks={"full": full, "linear": linear}
        )
        return hidden

    def _forward_images(
        self,
        batch: ForwardBatch,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        padded: bool,
    ) -> torch.Tensor:
        """Final hidden states of image prompts: the vision tower's features in place of the placeholders.

        The rotary positions come from the batch's host-side token IDs, so the
        forward never reads the device back.
        """
        positions, image_features = self._media(
            batch, batch.input_ids.cpu(), batch.attention_mask.cpu()
        )
        images = cast(ImageInputs, batch.images)
        videos = images.videos
        hidden: torch.Tensor = cast(Any, self.backbone).forward_images(
            input_ids,
            attention_mask,
            image_features,
            images.token_id,
            positions,
            padded,
            videos=(
                (videos.features.to(self.device), videos.token_id)
                if videos is not None
                else None
            ),
        )
        return hidden

    def _media(
        self, batch: ForwardBatch, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotary positions ``[3, B, L]`` of padded host rows with image placeholders, and the image features.

        The rotary positions come from the batch's host-side token IDs, so the
        forward never reads the device back.
        """
        images = cast(ImageInputs, batch.images)
        if not hasattr(self.backbone, "forward_images"):
            raise ValueError(f"the {self.spec.name} backbone reads no images")
        (image_features, _), _video_inputs, merge = self._media_inputs(
            images, batch.input_ids
        )
        videos = images.videos
        positions = rope_index(
            input_ids,
            attention_mask,
            images.grids,
            images.token_id,
            merge,
            video_grids=videos.grids if videos is not None else None,
            video_token_id=videos.token_id if videos is not None else None,
        ).to(self.device)
        return positions, image_features

    def _forward_packed(self, batch: ForwardBatch) -> ForwardOutput:
        """Rows back to back in one row (``ForwardBatch.packed``, ``models/packed.py``).

        Image rows take the rotary positions each row has alone (``rope_index``
        over the rows left-padded on the host), laid out as the packed row.
        """
        if self.packed_reason is not None:
            raise ValueError(f"packed forwards are unavailable: {self.packed_reason}")
        if sum(batch.lengths) != batch.input_ids.shape[-1]:
            raise ValueError("packed lengths do not cover the input IDs")
        graphs = self.branch_graphs
        if (
            batch.images is None
            and self._rows_branch()
            and self.static_branches()
            # Past the graphs' token limit the static layout runs eager, which costs more than packed rows.
            and graphs is not None
            and sum(batch.lengths) <= graphs.max_tokens
            and self._reads_last(batch)
        ):
            return self._rows_static(batch)
        layout = Packed(batch.lengths, self.device)
        input_ids = batch.input_ids.to(self.device)
        backbone = cast(Any, self.backbone)
        with torch.inference_mode(), self.autocast():
            if batch.images is None:
                hidden = backbone.forward_packed(input_ids, layout)
            else:
                host = batch.input_ids.reshape(-1).cpu()
                width = layout.max_length
                rows = torch.zeros((layout.rows, width), dtype=host.dtype)
                mask = torch.zeros((layout.rows, width), dtype=torch.long)
                for row, (start, end) in enumerate(
                    zip(
                        layout.cu_seqlens_cpu[:-1].tolist(),
                        layout.cu_seqlens_cpu[1:].tolist(),
                        strict=True,
                    )
                ):
                    rows[row, width - (end - start) :] = host[start:end]
                    mask[row, width - (end - start) :] = 1
                positions, image_features = self._media(batch, rows, mask)
                positions = positions[:, mask.to(positions.device).bool()][:, None]
                videos = batch.images.videos
                hidden = backbone.forward_images_packed(
                    input_ids,
                    layout,
                    image_features,
                    batch.images.token_id,
                    positions,
                    videos=(
                        (videos.features.to(self.device), videos.token_id)
                        if videos is not None
                        else None
                    ),
                )
            flat = hidden[0]
            gathered = flat[batch.gather.to(self.device)]
            queried = flat[batch.query.to(self.device)]
        return ForwardOutput(gathered=gathered, query=queried)

    def tower_features(
        self,
        name: str,
        pixel_values: torch.Tensor,
        grids: list[tuple[int, int, int]],
        packed: bool = False,
    ) -> torch.Tensor:
        tower = self.towers.get(name)
        if tower is None:
            raise ValueError(f"the {self.spec.name} model has no {name} tower")
        with torch.inference_mode(), self.autocast():
            if packed and self.packed_reason is None:
                features: torch.Tensor = tower(
                    pixel_values.to(self.device), grids, packed=True
                )
            else:
                features = tower(pixel_values.to(self.device), grids)
        return features

    def encode(self, batch: EncoderBatch) -> EncoderOutput:
        """Hidden states at the batch's exits, through its branch if it names one.

        Packed rows stay packed and padded rows padded. A reduced batch runs its
        stack's reduced copy when one is loaded, and every stack has its graphs.
        A batch that names a tower runs it on its named inputs. Towers carry
        image/audio inputs with no token count, so they run the configured
        count and stay out of the token-size learning, as does a batch whose
        images run the tower inside it (pixel values without features).
        """
        images = batch.images
        if batch.tower is not None or (images is not None and images.features is None):
            return self._untimed(lambda: self._encode(batch))
        return self._with_threads(batch.input_ids.numel(), lambda: self._encode(batch))

    def _encode(self, batch: EncoderBatch) -> EncoderOutput:
        if batch.tower is not None:
            return self._encode_tower(batch)
        if batch.images is not None:
            return self._encode_images(batch)
        stack = self.backbone if batch.branch is None else self.branches[batch.branch]
        if not hasattr(stack, "encode"):
            return self._encode_decoder(batch)
        reduced = batch.reduced and batch.branch in self.reduced
        if reduced:
            stack = self.reduced[batch.branch]
        backbone = cast(models.EncoderBackbone, stack)
        graphs = (self.reduced_graphs if reduced else self.encoder_graphs).get(
            batch.branch
        )
        context = self.reduced_autocast if reduced else self.autocast
        exits = tuple(batch.layers) or (backbone.num_layers,)
        if batch.lengths is not None:
            if sum(batch.lengths) != batch.input_ids.numel():
                raise ValueError("packed lengths do not cover the input IDs")
            if graphs is not None:
                with torch.inference_mode(), context():
                    hidden = graphs(
                        batch.input_ids, batch.lengths, exits, batch.normalize_exits
                    )
                return EncoderOutput(hidden=hidden)
            input_ids = batch.input_ids.to(self.device)
            layout = backbone.packed(
                batch.lengths, self.device, uniform=self.batch_invariant
            )
        else:
            input_ids = batch.input_ids.to(self.device)
            rows, width = input_ids.shape
            # Only NPUs replay padded batches: on CUDA and ROCm the eager padded
            # layout keeps answers byte-identical to the released runtime, except
            # that ROCm rows past ultrabert.BLOCKS_FROM move by up to 5e-6.
            if (
                graphs is not None
                and batch.attention_mask is not None
                and self.device.type == "npu"
            ):
                with torch.inference_mode(), context():
                    replayed = graphs.padded(
                        input_ids, batch.attention_mask, exits, batch.normalize_exits
                    )
                if replayed is not None:
                    return EncoderOutput(hidden=replayed)
            layout = backbone.padded(batch.attention_mask, rows, width, self.device)
        with torch.inference_mode(), context():
            hidden = backbone.encode(input_ids, layout, exits, batch.normalize_exits)
        return EncoderOutput(hidden=hidden)

    def _encode_images(self, batch: EncoderBatch) -> EncoderOutput:
        """Padded rows whose image placeholders read the vision tower's features (``EncoderBatch.images``)."""
        images = cast(ImageInputs, batch.images)
        if batch.lengths is not None or batch.branch is not None or batch.reduced:
            raise ValueError(
                "image inputs run padded rows on the backbone's own stack: "
                "never packed, branched or reduced"
            )
        if images.videos is not None:
            raise ValueError("encoder batches read no videos")
        if not hasattr(self.backbone, "encode"):
            raise ValueError(f"the {self.spec.name} backbone is not an encoder")
        backbone = cast(models.ImageEncoderBackbone, self.backbone)
        exits = tuple(batch.layers) or (backbone.num_layers,)
        input_ids = batch.input_ids.to(self.device)
        rows, width = input_ids.shape
        layout = backbone.padded(batch.attention_mask, rows, width, self.device)
        placeholders = int((batch.input_ids == images.token_id).sum())
        with torch.inference_mode(), self.autocast():
            (features, token_id), _videos, _merge = self._media_inputs(
                images, batch.input_ids
            )
            if features.shape[0] != placeholders:
                raise ValueError(
                    f"{placeholders} image tokens but the features hold {features.shape[0]}"
                )
            embeds = backbone.embed(input_ids, (features, token_id))
            hidden = backbone.encode(
                input_ids,
                layout,
                exits,
                batch.normalize_exits,
                inputs_embeds=embeds,
            )
        return EncoderOutput(hidden=hidden)

    def _encode_tower(self, batch: EncoderBatch) -> EncoderOutput:
        """One tower's named outputs (all of them unless ``batch.outputs`` names some)."""
        assert batch.tower is not None
        tower = self.towers.get(batch.tower)
        if tower is None:
            raise ValueError(
                f"no tower {batch.tower!r} is loaded; loaded: {sorted(self.towers)}"
            )
        inputs = {
            name: value.to(self.device) for name, value in batch.graph_inputs.items()
        }
        with torch.inference_mode(), self.autocast():
            outputs = tower(**inputs)
        if batch.outputs:
            outputs = {name: outputs[name] for name in batch.outputs}
        return EncoderOutput(outputs=outputs)

    def _encode_decoder(self, batch: EncoderBatch) -> EncoderOutput:
        """A decoder's last layer (embedders such as Qwen3-Embedding): right-padded causal rows.

        Causal attention never reads a later position, so padding changes no
        real token; packed requests come back packed.
        """
        last = len(cast(nn.ModuleList, self.backbone.layers))
        if set(batch.layers) - {last}:
            raise ValueError(f"a decoder backbone serves its last layer ({last}) only")
        if batch.lengths is not None:
            width = max(batch.lengths)
            mask = torch.arange(width)[None, :] < torch.tensor(batch.lengths)[:, None]
            input_ids = torch.zeros(mask.shape, dtype=torch.long)
            input_ids[mask] = batch.input_ids.cpu()
        else:
            assert batch.attention_mask is not None
            input_ids, mask = batch.input_ids, batch.attention_mask.bool()
        with torch.inference_mode(), self.autocast():
            hidden = self.backbone(
                input_ids.to(self.device), mask.to(self.device, torch.long)
            )
        if batch.lengths is not None:
            hidden = hidden[mask.to(hidden.device)]
        return EncoderOutput(hidden={last: hidden})

    def _modules(self) -> tuple[nn.Module, ...]:
        return (self.backbone, *self.branches.values(), *self.towers.values())

    def _parameters(self) -> list[nn.Parameter]:
        """Every parameter once (branches share the backbone's embedding)."""
        unique = {
            id(parameter): parameter
            for module in self._modules()
            for parameter in module.parameters()
        }
        return list(unique.values())

    def _quantized(
        self,
    ) -> list[quantized.Int4Linear | quantized.Float8Linear | quantized.NVFP4Linear]:
        return [
            layer for module in self._modules() for layer in quantized.layers(module)
        ]

    def _packed_invariant(self) -> bool:
        """Whether this model's packed linears pass ``onednn.invariant`` at the count its forwards use."""
        adaptive_threads.CpuTeam.apply(self._cpu_threads)
        return onednn.invariant(self._packed())

    @property
    def _lays_out_linears(self) -> bool:
        """A variant, or an approximate linear the model consents to, lays the weights
        out once at load; the reference keeps ``nn.Linear``."""
        return not self.keeps_stored and (
            self.linear.variant is not None or not self.linear.exact
        )

    def _laid_out(
        self,
    ) -> list[onednn.PackedLinear | zentorch.ZentorchLinear | TransposedLinear]:
        """Every laid-out linear once (branches share the backbone's layers): its weight is a
        buffer, counted through ``weight_elements``."""
        unique = {
            id(layer): layer
            for module in self._modules()
            for layer in module.modules()
            if isinstance(
                layer,
                (onednn.PackedLinear, zentorch.ZentorchLinear, TransposedLinear),
            )
        }
        return list(unique.values())

    def _packed(self) -> list[onednn.PackedLinear]:
        return [
            layer
            for module in self._modules()
            for layer in module.modules()
            if isinstance(layer, onednn.PackedLinear)
        ]

    def max_forward_tokens(self) -> int | None:
        """Tokens one GPU forward may hold before a gated-delta q / k / v outgrows FLA's offsets."""
        config = self.spec.backbone.config
        heads = config.get("linear_num_value_heads")
        if self.device.type == "cpu" or not heads:
            return None
        width: int = heads * max(
            config["linear_key_head_dim"], config["linear_value_head_dim"]
        )
        return GATED_DELTA_ELEMENTS // width

    def parameter_count(self) -> int:
        packed = sum(layer.weight_elements for layer in self._laid_out())
        packed += sum(layer.weight_elements for layer in self._quantized())
        return packed + sum(parameter.numel() for parameter in self._parameters())

    def memory_bytes(self) -> int:
        copy_bytes = sum(linear_bytes(view) for view in self.reduced.values())
        packed = sum(
            layer.packed.numel() * layer.packed.element_size()
            for layer in self._laid_out()
        )
        packed += sum(layer.stored_bytes() for layer in self._quantized())
        head = self.lm_head
        embed = getattr(self.backbone, "embed_tokens", None)
        extra = 0
        if (
            head is not None
            and embed is not None
            and head.data_ptr() != embed.weight.data_ptr()
        ):
            extra = head.numel() * head.element_size()
        return (
            copy_bytes
            + packed
            + extra
            + sum(p.numel() * p.element_size() for p in self._parameters())
        )

    def place(self, module: ModuleT) -> ModuleT:
        """A head on this device, its linear layers laid out like the backbone's."""
        module = module.to(self.device)
        if self._lays_out_linears:
            lay_out_linears(module, self.linear.fn)
        return module

    def stop_points(self) -> list[nn.Module]:
        """Every layer of the stacks, towers and reduced copies: the children of their layer lists."""
        layers = {
            id(layer): layer
            for stack in (
                *self._modules(),
                *self.reduced.values(),
                *([] if self.adapted is None else [self.adapted]),
            )
            for module in stack.modules()
            if isinstance(module, nn.ModuleList)
            for layer in module
        }
        return list(layers.values())

    def close(self) -> None:
        self.backbone = None  # type: ignore[assignment]  # close() releases the backbone; a closed model runs nothing
        self.adapted = None
        self.contexts = None
        self.lm_head = None
        self.branches = {}
        self.towers = {}
        self.reduced = {}
        self.encoder_graphs = {}
        self.reduced_graphs = {}
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def _forward_branches(
    backbone: models.StateOnceBackbone, keeper: Keeper | StaticKeeper | None
) -> Callable[..., torch.Tensor]:
    """The backbone's branched forward, which also hands ``keeper`` what its states leave."""
    if keeper is None:
        return backbone.forward_branches
    return partial(cast(Qwen3_5Backbone, backbone).forward_branches, keeper=keeper)


@dataclass
class HostStacks:
    """A backbone, its branches and towers loaded in host memory, in the dtypes the device holds them in."""

    backbone: nn.Module
    branches: dict[str, nn.Module]
    towers: dict[str, nn.Module]
    residency: dict[str, int] | None


class NativeEngine(Engine):
    name = "native"
    auto_priority = 0
    dtypes = ("auto", "float32", "bfloat16", "float16")
    splits: ClassVar[bool] = True

    @classmethod
    def descriptor(cls) -> dict[str, Any]:
        return {
            **super().descriptor(),
            "architectures": sorted(models.ARCHITECTURES),
            "outputs": ["gathered", "hidden"],
            "encoder_layouts": ["padded", "packed"],
            "shared_context": True,
            "state_once": list(LAYOUTS),
            "lora": "peft-unmerged",
        }

    def supports(self, spec: ModelSpec, device: DeviceInfo) -> str | None:
        for backbone in (spec.backbone, *spec.towers.values()):
            if backbone.model_type not in models.ARCHITECTURES:
                return f"no native {backbone.model_type!r} backbone"
        if (
            device.accelerator != "cpu"
            and not device.bf16
            and spec.dtype.needs_gpu_bf16
        ):
            return f"{device.label} has no BF16 support"
        if device.accelerator == "cpu" and spec.dtype.cpu_weights == "float16":
            return "float16 runs on GPUs; use bfloat16 or float32 on a CPU"
        return None

    def read(
        self,
        spec: ModelSpec,
        accelerator: Accelerator,
        device: DeviceInfo,
        options: EngineOptions,
    ) -> Callable[[], NativeEngineModel]:
        """The checkpoint in host memory, in the dtypes the device holds; copying it there is the device work.

        On the CPU the host copy is the model's weights, and every CPU torch
        op of the process runs on the CPU's device thread (one OpenMP team),
        so all of the load is device work there.
        """
        if device.accelerator == "cpu":
            return partial(self.load, spec, accelerator, device, options)
        stacks = self._host(spec, accelerator, device, options)
        return partial(self._place, stacks, spec, accelerator, device, options)

    def load(
        self,
        spec: ModelSpec,
        accelerator: Accelerator,
        device: DeviceInfo,
        options: EngineOptions,
    ) -> NativeEngineModel:
        stacks = self._host(spec, accelerator, device, options)
        return self._place(stacks, spec, accelerator, device, options)

    def _host(
        self,
        spec: ModelSpec,
        accelerator: Accelerator,
        device: DeviceInfo,
        options: EngineOptions,
    ) -> HostStacks:
        if options.threads:
            torch.set_num_threads(options.threads)
        target = accelerator.torch_device(device)
        # A backbone held in a reduced dtype is read straight into it: the same
        # values as an FP32 read and a cast, without the FP32 copy in host memory.
        held = (
            spec.dtype.cpu_weights if target.type == "cpu" else spec.dtype.gpu_weights
        )
        dtype = getattr(torch, held) if held else torch.float32
        # A GPU model keeps checkpoint tensors in their file mapping until placed.
        private = target.type == "cpu"
        backbone_spec = spec.backbone
        backbone = build_on_meta(backbone_spec)
        if backbone_spec.quantized is not None:
            quantized.install(
                backbone, backbone_spec.quantized, backbone_spec.weight_prefix
            )
        if options.keep_stored:
            lay_out_linears(backbone, hold_stored)
        load_backbone(
            backbone,
            backbone_spec.weight_files,
            backbone_spec.weight_prefix,
            dtype=dtype,
            private=private,
        )
        lora = backbone_spec.lora
        if lora is not None:
            if options.merge_lora:
                raise ValueError(
                    "merged LoRA changes answers; the runtime runs adapters unmerged"
                )
            with torch.device("meta"):
                attach(
                    backbone,
                    list(lora.target_modules),
                    lora.rank,
                    lora.alpha / lora.rank,
                )
            load_adapter(backbone, lora.weight_files)
        branches = {
            name: load_branch(backbone, backbone_spec, name, private)
            for name in backbone_spec.branches
        }
        clash = sorted(set(branches) & set(backbone_spec.adapters))
        if clash:
            raise ValueError(f"an adapter and a branch share a name: {clash}")
        branches |= {
            name: load_adapter_network(backbone, backbone_spec, name, dtype, private)
            for name in backbone_spec.adapters
        }
        towers = {
            name: load_tower(tower, dtype, private)
            for name, tower in spec.towers.items()
        }
        modules = (backbone, *branches.values(), *towers.values())
        leftovers = [
            name
            for module in modules
            for name, tensor in (*module.named_parameters(), *module.named_buffers())
            if tensor.is_meta
        ]
        if leftovers:
            raise ValueError(f"backbone parameters were not loaded: {leftovers[:3]}")
        residency = None
        for module in modules:
            if held:
                cast_parameters(module, dtype)
                continue
            if options.keep_stored and module is backbone:
                continue  # read in FP32 but for the weights it keeps
            module.float()
            if target.type != "cpu" and spec.dtype.bf16_resident:
                residency = keep_linear_bf16(module)
        return HostStacks(backbone, branches, towers, residency)

    def _place(
        self,
        stacks: HostStacks,
        spec: ModelSpec,
        accelerator: Accelerator,
        device: DeviceInfo,
        options: EngineOptions,
    ) -> NativeEngineModel:
        target = accelerator.torch_device(device)
        split = options.split
        if split is not None:
            split_backbone(stacks, spec, split, target)
        for module in (
            stacks.backbone,
            *stacks.branches.values(),
            *stacks.towers.values(),
        ):
            if split is None or module is not stacks.backbone:
                module.to(target)
            module.eval()
            quantized.prepare(module)
        kind = (
            spec.dtype.reduced_cpu if target.type == "cpu" else spec.dtype.reduced_gpu
        )
        return NativeEngineModel(
            stacks.backbone,
            accelerator,
            device,
            spec,
            options,
            stacks.residency,
            stacks.branches,
            kind if options.reduced_precision and spec.encoder else None,
            stacks.towers,
        )


def split_backbone(
    stacks: HostStacks, spec: ModelSpec, split: Split, target: torch.device
) -> None:
    """The backbone's layers on the devices of ``split``, which runs a Qwen3.5 backbone alone."""
    if spec.backbone.model_type != MODEL_TYPE or not isinstance(
        stacks.backbone, Qwen3_5Backbone
    ):
        raise ValueError(
            f"a split runs Qwen3.5 decoder layers only, not {spec.backbone.model_type!r}"
        )
    if stacks.branches:
        raise ValueError("a split model runs no branches or adapter networks")
    if spec.backbone.gated:
        raise ValueError("a split model runs no gated adapters")
    if spec.backbone.branch_adapters:
        raise ValueError("a split model runs no branch adapters")
    if split.devices[split.towers] != target:
        raise ValueError(
            f"a split model's towers run on its device {target}, not {split.devices[split.towers]}"
        )
    stacks.backbone.split_across(split)


def build_on_meta(spec: BackboneSpec) -> nn.Module:
    """The architecture without allocating weights; its computed buffers (rotary tables, indices) on the CPU."""
    with torch.device("meta"):
        module = models.build(spec.model_type, spec.config)
    if hasattr(module, "rotary_emb"):
        module.rotary_emb = type(module.rotary_emb)(spec.config)
    if hasattr(module, "computed_buffers"):
        cast(models.ComputedBuffers, module).computed_buffers()
    return module


def bf16_resident_parameters(spec: BackboneSpec) -> int:
    """How many backbone parameters ``keep_linear_bf16`` holds in BF16 on a GPU, read from the checkpoint headers.

    Counts the Linear weights the checkpoint stores in BF16; FP32-stored ones
    that happen to be BF16-exact count as FP32, so the count never exceeds
    what the engine holds.
    """
    from safetensors import safe_open

    if spec.model_type not in models.ARCHITECTURES:
        return 0
    module = build_on_meta(spec)
    shared = {
        id(parameter)
        for layer in module.modules()
        if not isinstance(layer, nn.Linear)
        for parameter in layer.parameters(recurse=False)
    }
    linear = {
        f"{owner}.{leaf}" if owner else leaf: parameter.numel()
        for owner, layer in module.named_modules()
        if isinstance(layer, nn.Linear)
        for leaf, parameter in layer.named_parameters(recurse=False)
        if id(parameter) not in shared
    }
    prefix = spec.weight_prefix
    count = 0
    for path in spec.weight_files:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            names = handle.keys()
            for name in names:
                if not name.startswith(prefix):
                    continue
                numel = linear.pop(name[len(prefix) :], 0)
                if numel and handle.get_slice(name).get_dtype() == "BF16":
                    count += numel
    return count


def load_tower(
    spec: BackboneSpec, dtype: torch.dtype = torch.float32, private: bool = True
) -> nn.Module:
    """A tower (``ModelSpec.towers``): every tensor under its prefix must belong to it."""
    tower = build_on_meta(spec)
    load_backbone(
        tower,
        spec.weight_files,
        spec.weight_prefix,
        strict=True,
        dtype=dtype,
        private=private,
    )
    return tower


def load_branch(
    backbone: nn.Module, spec: BackboneSpec, name: str, private: bool = True
) -> nn.Module:
    """A branch of a branched encoder: its own layer stack and final norm over the backbone's embedding."""
    branch = spec.branches[name]
    with torch.device("meta"):
        view = models.build(spec.model_type, spec.config)
    holder = nn.Module()
    holder.layers = view.layers
    holder.final_norm = view.final_norm
    load_backbone(
        holder,
        branch.weight_files,
        renames={
            f"{branch.layers}.": "layers.",
            f"{branch.final_norm}.": "final_norm.",
        },
        private=private,
    )
    view.embeddings = backbone.embeddings
    view.rotary_emb = backbone.rotary_emb
    return view
