"""Plugin interfaces: model family, engine and accelerator.

A family owns a model format's task contract (package format, rendering,
readout, answers, limits) and declares the API surfaces it serves. An engine
executes a backbone described by a ``ModelSpec`` on an accelerator and returns
gathered hidden rows (decoders), hidden states at layer exits (encoders) or
named graph outputs. An accelerator describes a device class and supplies
kernels. How queued requests become forwards is the scheduler's, set by each
served model's engine arguments (``scheduler/batching.py``). Built-in plugins
register through the same entry points as third-party ones
(``plugins/registry.py``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Generic,
    Literal,
    Protocol,
    TypeVar,
    final,
)

from ..quantization import FLOAT8, FLOAT8_DEVICES
from .registry import names

if TYPE_CHECKING:
    import torch

    from ..accel.kernels import KernelSet
    from ..quantization import QuantizedWeights
    from ..split import Split

# The API surfaces a model may serve (``/v1/<surface>``).
SURFACES = ("decisions", "classify", "embeddings", "rerank")


@final
class Expired:
    """What a job resolves to, instead of results, when its deadline passed in the queue (``DEADLINE``)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "DEADLINE"


DEADLINE: Final = Expired()

# ``HeadInfo`` fields, as the OpenAPI ``HeadCard`` declares them.
HeadKind = Literal["sequence", "scores", "token"]
Overflow = Literal["reject", "truncate", "window"]
Reduction = Literal["max", "span_union"]


class WorkItem(Protocol):
    """A plan's item as the scheduler and the result cache read it.

    ``ids`` (its token IDs) bound admission and batches. An item may also
    carry ``cost``, the tokens it costs a forward when it has no token IDs
    (images, audio), and ``cache_key``, a content hash of everything its
    result depends on. Items of a plan that share a ``cache_group`` are answered
    from the cache only if all of them are cached; otherwise all of them run
    (one that was cached keeps its value if the run expires), so a grouped item
    must stay runnable (no ``SurfacePlan.cache_lookups`` hit).
    All three are optional attributes.
    """

    @property
    def ids(self) -> Sequence[int]: ...


ItemT = TypeVar("ItemT", bound=WorkItem)
ResultT = TypeVar("ResultT")
ModuleT = TypeVar("ModuleT", bound="torch.nn.Module")
# A plan's results: one per item in order, ``DEADLINE`` for an item that
# expired while others were cached, or ``DEADLINE`` for the whole plan.
Results = list[ResultT | Expired] | Expired


class UnsupportedSurfaceError(Exception):
    """The model does not serve the requested surface (HTTP 422)."""

    def __init__(self, surface: str, model: str | None = None):
        where = f" {model}" if model else ""
        super().__init__(f"model{where} does not serve /v1/{surface}")
        self.surface = surface


# ---------------------------------------------------------------------------
# Packages and specs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackageRef:
    """A model package on local disk, as resolved by the registry."""

    root: Path
    repo_id: str | None = None
    revision: str | None = None


@dataclass(frozen=True)
class RegistryOptions:
    """Resolution and policy settings a family needs while verifying a package.

    ``model_options`` are the served model's family options (``--models``
    file ``options``), for example a pinned pair-scorer exit; families ignore
    keys they do not define and reject values they cannot honour.
    """

    cache_dir: str | Path | None = None
    offline: bool = False
    base_path: str | Path | None = None
    accept_licences: tuple[str, ...] = ()
    model_options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerifiedPackage:
    """A package whose bytes matched its manifest; no model code has run."""

    ref: PackageRef
    family: str
    model_name: str
    manifest: dict[str, Any]
    manifest_sha256: str
    model_sha256: str
    max_input_tokens: int
    licence: str | None
    loaded_parameters: int | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DtypePolicy:
    """How a backbone holds and computes its tensors on a device.

    This is the precision the model was published in, which ``--dtype auto``
    runs (``dtypes.apply`` derives the policy of any other ``--dtype``).
    ``autocast`` applies only on GPUs; CPU inference runs in ``weights`` dtype.
    ``bf16_resident`` holds BF16-exact Linear weights in BF16 on GPUs, which
    BF16 autocast multiplies with anyway. ``gpu_weights`` holds every backbone
    parameter in that dtype on GPUs, so the hidden-state stream follows it
    (released runtimes that load the backbone in BF16); CPU keeps ``weights``
    unless ``cpu_weights`` names the dtype a released runtime held there too.
    ``reduced_gpu`` / ``reduced_cpu`` consent to a faster copy of the
    backbone's linear layers, which the batches that merge requests run
    (``EngineOptions.reduced_precision``): ``"bfloat16"`` on GPUs; on CPUs
    ``"bfloat16"`` (only where ``DeviceInfo.bf16``), ``"float32-packed"``
    (oneDNN's pre-packed FP32 linear) or ``"int8"`` (dynamic); None keeps the
    exact weights. ``approximate_kernels`` consents to an accelerator's
    approximate kernels on GPUs and NPUs, ``approximate_cpu_kernels`` to the
    CPU accelerator's (``EngineOptions.exact_kernels_only`` off), each on the
    strength of a record on that device class: a GPU record says nothing about
    a CPU kernel, and the reverse. Each is True for every slot, or the names of
    the slots (``linear``, ``sdpa``) the family's record covers, so a kernel
    added to another slot later does not change its answers.
    ``approximate_accelerators`` scopes ``approximate_kernels`` to the named
    accelerators (None: every GPU and NPU accelerator the spec runs on); a bare
    accelerator name covers every device of that accelerator, and an
    ``accelerator:target`` entry covers only that target
    (``Accelerator.kernel_target``: an NPU's CANN soc_version, a GPU's arch);
    the CPU consent is ``approximate_cpu_kernels`` alone.
    ``cpu_bf16_references`` names the CPU hardware keys
    (``CPUAccelerator.golden_reference``) on which every golden request has a
    BF16 reference: on such a host ``--dtype auto`` holds BF16 instead of
    ``cpu_weights`` (``dtypes.on_host``), checked against that reference. Consented
    copies and kernels run by default at the published precision, so a family
    consents only where its records show no decision changed and at least 99%
    agreement per answer type against the model's own batches (embeddings:
    cosine of at least 0.999).
    """

    weights: str = "float32"
    autocast: str | None = "bfloat16"
    head: str = "float32"
    bf16_resident: bool = True
    gpu_weights: str | None = None
    cpu_weights: str | None = None
    reduced_gpu: str | None = None
    reduced_cpu: str | None = None
    approximate_kernels: bool | frozenset[str] = False
    approximate_cpu_kernels: bool | frozenset[str] = False
    cpu_bf16_references: frozenset[str] = frozenset()
    approximate_accelerators: frozenset[str] | None = None

    def consents_on(
        self, accelerator: str, cpu: bool, target: str | None = None
    ) -> bool | frozenset[str]:
        """The approximate kernels this policy consents to on ``accelerator`` (a CPU's or another device class's).

        ``approximate_accelerators`` scopes ``approximate_kernels`` only: the
        CPU consent rests on a CPU record of its own. A bare accelerator name
        covers every target of that accelerator; an ``accelerator:target``
        entry (``target`` is ``Accelerator.kernel_target``) covers only that
        target, and an unknown target matches no scoped entry.
        """
        if cpu:
            return self.approximate_cpu_kernels
        if self.approximate_accelerators is not None:
            named = accelerator in self.approximate_accelerators or (
                target is not None
                and f"{accelerator}:{target}" in self.approximate_accelerators
            )
            if not named:
                return False
        return self.approximate_kernels

    @property
    def needs_gpu_bf16(self) -> bool:
        """Whether GPU autocast or weight storage requires BF16 support."""
        return self.autocast == "bfloat16" or self.gpu_weights == "bfloat16"


@dataclass(frozen=True)
class LoRASpec:
    """An unmerged PEFT LoRA adapter over a pinned base backbone."""

    adapter_config: dict[str, Any]
    weight_files: tuple[Path, ...]
    rank: int
    alpha: float
    target_modules: tuple[str, ...]


@dataclass(frozen=True)
class BranchSpec:
    """Another layer stack of a branched encoder over the backbone's embedding.

    Its weights are named ``<layers>.<i>.*`` and ``<final_norm>.*`` in ``weight_files``.
    """

    weight_files: tuple[Path, ...]
    layers: str
    final_norm: str


@dataclass(frozen=True)
class AdapterSpec:
    """A LoRA adapter network over the backbone, selected like a branch (``EncoderBatch.branch``).

    ``weight_files`` hold, under ``weight_prefix``, the unmerged LoRA factors
    of every ``targets`` Linear (``<module>.lora_A`` / ``<module>.lora_B``)
    and the tensors the adapter trained apart from the backbone (whole top
    layers, with a LoRA-wrapped Linear's weight named ``<module>.base.weight``).
    Every other parameter is the backbone's own, shared, never copied; the
    embedding, rotary tables and final norm are the backbone's modules.
    ``base(x) + (alpha / rank) * B(A(x))``, unmerged.
    """

    weight_files: tuple[Path, ...]
    rank: int
    alpha: float
    targets: tuple[str, ...]
    weight_prefix: str = ""


@dataclass(frozen=True)
class GatedAdapterSpec:
    """A gated LoRA adapter on the backbone's own Linears, switched on per forward (``ForwardBatch.adapter``).

    ``weight_file`` holds FP32 factors ``<module>.A`` (rank x in) and
    ``<module>.B`` (out x rank), modules named as in the backbone. With the
    adapter on, a wrapped Linear returns
    ``base(x) + ((x.float() @ A.T) @ B.T * (alpha / rank)).to(base(x).dtype)``
    on the gated rows and ``base(x)`` itself on every other row; with every
    adapter off it is the base computation, bit for bit.
    """

    weight_file: Path
    rank: int
    alpha: float


@dataclass(frozen=True)
class AdapterGate:
    """Which gated adapter(s) a forward runs (``GatedAdapterSpec``).

    Single-adapter form: ``name`` on ``rows`` (``None``: every row).
    Multi-adapter form: ``per_row`` gives each batch row's adapter name (or ``None`` for base).
    """

    name: str | None = None
    rows: tuple[bool, ...] | None = None
    per_row: tuple[str | None, ...] | None = None


@dataclass(frozen=True)
class BranchAdapterSpec:
    """A LoRA adapter on the backbone's own Linears that a branched forward routes to some blocks only
    (``BranchBatch.adapters``), and from a layer up to some states' rows (``BranchBatch.forks``).

    ``weight_file`` holds FP32 factors ``<prefix><module>.lora_a`` (rank x
    in) and ``<prefix><module>.lora_b`` (out x rank), modules named as in the
    backbone after ``prefix``. A wrapped Linear computes ``y = base(x)`` and
    adds ``((x[rows].float() @ A.T) @ B.T * (alpha / rank)).to(y.dtype)`` at
    each routed adapter's packed rows (``index_add``): every other row is
    ``base(x)`` bit for bit, and with no adapter routed it is ``base(x)``
    itself, as an extension package's ``MultiBranchLoRALinear`` reads it.
    """

    weight_file: Path
    rank: int
    alpha: float
    prefix: str = ""


@dataclass(frozen=True)
class LMHeadSpec:
    """How a decoder reads next-token logits from its last hidden state.

    ``tied`` uses the input embedding (the checkpoint's ``tie_word_embeddings``).
    Otherwise ``weight_file`` holds ``tensor``, cast to the embedding's dtype:
    vela3-flash's grafted definition head.
    """

    tied: bool = True
    weight_file: Path | None = None
    tensor: str = "lm_head.weight"


@dataclass(frozen=True)
class BackboneSpec:
    """A backbone architecture and the files that hold its weights.

    ``branches`` names extra layer stacks that share the embedding; an encoder
    batch selects one with ``EncoderBatch.branch``. ``adapters`` names LoRA
    adapter networks over the backbone (``AdapterSpec``), selected the same
    way and never sharing a name with a branch. ``quantized`` names the linear
    layers the checkpoint holds as int4, FP8 or NVFP4 weights (``quantization.py``).
    ``gated`` names gated LoRA adapters on the backbone's own Linears
    (``GatedAdapterSpec``), one of which a forward may switch on.
    ``branch_adapters`` names LoRA adapters on the backbone's own Linears that
    a branched forward routes to some of its blocks (``BranchAdapterSpec``).
    ``lm_head`` is how ``generate`` reads next-token logits; none on a model that does not generate.
    """

    model_type: str
    config: dict[str, Any]
    weight_files: tuple[Path, ...]
    weight_prefix: str = ""
    lora: LoRASpec | None = None
    branches: Mapping[str, BranchSpec] = field(default_factory=dict)
    quantized: QuantizedWeights | None = None
    adapters: Mapping[str, AdapterSpec] = field(default_factory=dict)
    gated: Mapping[str, GatedAdapterSpec] = field(default_factory=dict)
    branch_adapters: Mapping[str, BranchAdapterSpec] = field(default_factory=dict)
    lm_head: LMHeadSpec | None = None

    @property
    def requires(self) -> Mapping[str, tuple[str, ...]]:
        """The device capabilities the architecture needs, per accelerator (``ModelSpec.requires``).

        Gated DeltaNet layers (Qwen3.5) solve triangular systems; on a CPU that needs LAPACK.
        FP8 weights need FP8 matrix units and NVFP4 weights FP4 matrix units,
        which every accelerator must report.
        """
        from ..quantization import NVFP4, NVFP4_CAPABILITY

        requires: dict[str, tuple[str, ...]] = (
            {"cpu": ("lapack",)} if self.model_type == "qwen3_5_text" else {}
        )
        scheme = self.quantized.scheme if self.quantized is not None else None
        capability = {FLOAT8: "float8", NVFP4: NVFP4_CAPABILITY}.get(scheme or "")
        if capability is not None:
            for name in names("accelerators"):
                requires[name] = (*requires.get(name, ()), capability)
        return requires


@dataclass(frozen=True)
class ModelSpec:
    """Everything an engine needs to build and run a backbone.

    ``graphs`` names ONNX graphs a package ships (``{"default": path}``), for
    engines that run a graph instead of building the backbone; ``encoder``
    marks a bidirectional encoder whose readout needs hidden states.
    ``kernel_variants`` maps a kernel slot to the variant the model's released
    runtime ran (``KernelSet.use_variants``); a slot without that variant on
    the device runs its reference. ``graph_threads`` caps a named graph's CPU
    intra-op threads where more of them only add wake-ups (a few-millisecond
    forward); other graphs use every configured thread. ``graph_spin_us``
    sets how long a named graph's idle CPU threads spin before they sleep
    (0: never), where the engine's default bound lets them sleep inside a
    run; the engine may shorten it beside other engines' CPU models. ``requires``
    names, per accelerator, the capabilities its devices must report
    (``Accelerator.capabilities``) to serve the model; placement refuses a
    device that lacks one. ``towers`` are a multimodal model's other
    backbones by name (an image or audio encoder next to the text backbone),
    each its own architecture and weights; an encoder batch runs one with
    ``EncoderBatch.tower``. ``static_media`` lays branched states with images
    out as text states are, in the static layout whose graphs replay; where
    it is off, such a forward runs eagerly in the layout of its own sizes,
    which a family's records may have been read in.
    """

    name: str
    backbone: BackboneSpec
    dtype: DtypePolicy
    max_input_tokens: int
    graphs: Mapping[str, Path] = field(default_factory=dict)
    encoder: bool = False
    kernel_variants: Mapping[str, str] = field(default_factory=dict)
    graph_threads: Mapping[str, int] = field(default_factory=dict)
    graph_spin_us: Mapping[str, int] = field(default_factory=dict)
    requires: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    towers: Mapping[str, BackboneSpec] = field(default_factory=dict)
    static_media: bool = False


# ---------------------------------------------------------------------------
# Devices and engines
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeviceInfo:
    """One device an accelerator offers.

    ``bf16``: the device computes BF16 natively. ``integrated``: a CUDA or ROCm GPU
    that shares the host's memory.
    """

    accelerator: str
    index: int | None
    name: str
    total_memory: int | None = None
    free_memory: int | None = None
    bf16: bool = False
    arch: str | None = None
    integrated: bool = False

    @property
    def label(self) -> str:
        return (
            self.accelerator
            if self.index is None
            else f"{self.accelerator}:{self.index}"
        )


@dataclass(frozen=True)
class EngineOptions:
    """Execution switches the runtime derives from a model's engine arguments. Defaults are the exact path.

    ``exact_kernels_only`` off lets the kernels the model's ``DtypePolicy``
    consents to run. ``reduced_precision`` loads, next to the exact weights,
    the copy the policy consents to on its device. ``cpu_neighbors`` names
    the engines of the process's other CPU models (``auto`` where only loading
    can tell): threads an engine leaves spinning after a run slow another
    engine's next forward on those cores. ``split`` runs the decoder layers in
    stages on several devices of one accelerator (``vllm_srun.split``).
    ``batch_invariant`` runs each kernel slot's ``invariant`` variant where the
    device registers one (``KernelSet.use_invariant``). ``keep_stored`` keeps a
    decoder's Linear weights in the BF16 they are stored in on a CPU that
    computes FP32 (``accel.widened_linear``).
    """

    graphs: bool = True
    fused_kernels: bool = True
    exact_kernels_only: bool = True
    merge_lora: bool = False
    reduced_precision: bool = False
    threads: int | None = None
    cpu_neighbors: frozenset[str] = frozenset()
    split: Split | None = None
    batch_invariant: bool = False
    keep_stored: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class VideoInputs:
    """The videos of a decoder batch: their tower ``features`` (merged, every row's videos, rows in order).

    ``grids`` holds each video's (t, h, w) patch grid in the same order; each
    group of ``h * w`` patches (a pair of frames) takes the next run of the
    batch's ``token_id`` placeholders.
    """

    features: torch.Tensor
    grids: list[tuple[int, int, int]]
    token_id: int


@dataclass
class ImageInputs:
    """The images of a decoder or encoder batch, for a model whose ``ModelSpec.towers`` holds a vision tower.

    ``pixel_values`` holds the patch rows of every image of every row, rows in
    order and each row's images in order; ``grids`` each image's (t, h, w)
    patch grid in the same order. The tower's features replace the batch's
    ``token_id`` placeholders, in the same order: an input's ``t * h * w``
    patches give ``t * h * w / merge**2`` features, ``merge`` being the
    tower's. A tower that reads fixed-size tiles (UltraVBERT) takes
    ``pixel_values`` as ``[frames, C, S, S]`` and one grid ``(1, S/patch,
    S/patch)`` per frame (tile or global view). ``features``, when given, are
    those features already computed (``EngineModel.tower_features``) and
    ``pixel_values`` is not read; ``videos`` are the rows' video inputs
    (decoder batches only). With ``levels`` ``[256]``, ``pixel_values`` holds
    uint8 levels, a quarter of the bytes to copy, and the tower reads
    ``levels[pixel_values]``.
    """

    pixel_values: torch.Tensor | None
    grids: list[tuple[int, int, int]]
    token_id: int
    tower: str = "vision"
    features: torch.Tensor | None = None
    videos: VideoInputs | None = None
    levels: torch.Tensor | None = None


@dataclass
class ForwardBatch:
    """Padded token rows and the positions whose hidden states the readout needs.

    ``gather`` holds per-row option endpoints padded with 0 to the widest row;
    ``query`` holds one query position per row; ``lengths`` the unpadded lengths.
    ``shared_prefix`` > 0 asks an engine that ``supports_shared_context`` to run the
    rows as one shared-context tree whose first ``shared_prefix`` tokens (common to
    every row, before any endpoint) are computed once. ``images`` are the rows'
    image inputs, for a backbone that reads them. ``packed`` asks an engine that
    ``supports_packed`` to run the rows back to back with no padding:
    ``input_ids`` is then ``[1, sum(lengths)]``, the rows in order, and ``gather``
    and ``query`` index that one row. ``states`` holds, per row, how many of its
    real tokens are its state block, for a backbone with a state-once layout
    (``BranchBatch``): each row then runs alone under the backbone's state-once
    mask, the computation a branched forward reproduces (never packed).
    ``adapter`` switches one of the backbone's gated adapters on for this
    forward, on the rows it names (``AdapterGate``; never packed, shared or
    with images). ``noncausal`` runs the padded text rows under the noncausal
    full-attention mask whatever the backbone's own layout (a state-once
    backbone with the whole prompt as one block).
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    gather: torch.Tensor
    query: torch.Tensor
    lengths: list[int]
    shared_prefix: int = 0
    images: ImageInputs | None = None
    packed: bool = False
    states: list[int] | None = None
    adapter: AdapterGate | None = None
    noncausal: bool = False


@dataclass
class ForwardOutput:
    gathered: torch.Tensor
    query: torch.Tensor


@dataclass
class EncoderBatch:
    """Rows for a bidirectional encoder: padded, or packed back to back.

    Padded: ``input_ids`` and ``attention_mask`` are ``[rows, tokens]`` and
    hidden states come back as ``[rows, tokens, hidden]``. Packed: ``lengths``
    (host-known) splits ``input_ids`` ``[N]`` into rows, ``attention_mask`` is
    unused, and hidden states come back as ``[N, hidden]``, so no position is
    padding. ``layers`` are the hidden-state exits the readout needs: 1-based layer
    indices, 0 for the embedding output, empty for the last layer only. An
    intermediate exit is the raw residual stream and the last layer is
    final-normalized (the Transformers ``hidden_states`` convention), unless
    ``normalize_exits`` asks for the final norm at every exit. One forward
    serves every requested exit. ``graph`` names the ``ModelSpec.graphs``
    entry an engine that runs graphs executes, ``graph_inputs`` are extra named
    inputs for it, and ``outputs`` the graph outputs the readout reads.
    ``branch`` runs one of the backbone's branches (``BackboneSpec.branches``)
    instead of its own layer stack. ``tower`` runs one of the model's towers
    (``ModelSpec.towers``) on ``graph_inputs`` instead of the backbone, and
    returns its named outputs. ``reduced`` runs the reduced-precision copy
    when the engine loaded one (approximate batches only), else the exact weights.
    ``images`` are the rows' image inputs, for a backbone that reads them
    (``ModelSpec.towers``): their features replace the ``token_id``
    placeholders before the first layer. Such a batch runs padded rows on the
    backbone's own exact stack, eagerly: never packed, branched, reduced or
    through graphs.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor | None
    layers: tuple[int, ...] = ()
    normalize_exits: bool = False
    graph: str = "default"
    graph_inputs: dict[str, torch.Tensor] = field(default_factory=dict)
    outputs: tuple[str, ...] = ()
    lengths: list[int] | None = None
    branch: str | None = None
    reduced: bool = False
    tower: str | None = None
    images: ImageInputs | None = None


@dataclass
class EncoderOutput:
    """Hidden states by layer exit ([batch, tokens, hidden]) and named graph outputs."""

    hidden: dict[int, torch.Tensor] = field(default_factory=dict)
    outputs: dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass
class TreeBatch:
    """Causal prefixes computed once, and blocks that each continue from one of them.

    Block ``i`` attends to prefix ``owners[i]`` and to itself (causally), with
    positions that continue after the prefix, so its states equal those of the
    sequence prefix + block. ``layout`` sets how an engine lays the tokens out,
    which changes rounding only: ``packed`` runs each prefix and its blocks back
    to back in one row (the fewest tokens); ``rows`` runs left-padded prefix rows
    and right-padded blocks as two tensors (the tensor shapes and operations of
    the Vela 2.0 packages' engine).
    """

    prefixes: list[list[int]]
    blocks: list[list[int]]
    owners: list[int]
    layout: Literal["packed", "rows"] = "packed"


@dataclass
class TreeOutput:
    """Final hidden states of every block's tokens, ``[blocks, width, hidden]`` (rows padded at the end)."""

    hidden: torch.Tensor


@dataclass
class BranchBatch:
    """States encoded once and the question blocks that branch from them, for a backbone with a state-once layout.

    ``states`` holds each state block's token IDs, ``blocks`` each question
    block's and ``owners`` the state each block continues; ``media`` holds each
    state's image (and video) inputs, None for a text state. The backbone's
    layout (its config's ``attention_mode``) never lets a state token attend to
    a block, so every block of a state branches from one encoding of it, with
    positions that continue after the state: a block's hidden states are those
    of the row state + block under that layout, up to rounding. The batch may
    hold the states of several requests; ``EngineModel.branch`` returns the
    final hidden state of each block's last token, ``[blocks, hidden]``.
    """

    states: list[list[int]]
    blocks: list[list[int]]
    owners: list[int]
    media: list[ImageInputs | None] | None = None
    # Per block, the readout positions as offsets from its last token (None: the last token only); ``branch``
    # then returns one hidden state per readout, blocks in batch order.
    readouts: list[tuple[int, ...]] | None = None
    # Per block, the branch adapter its rows run (``BackboneSpec.branch_adapters``); None: the backbone alone.
    adapters: list[str | None] | None = None
    # Per state, a branch adapter that also runs on the state's own rows from a layer index up (a forked
    # state, which only that adapter's blocks should read); None: the backbone alone.
    forks: list[tuple[str, int] | None] | None = None
    # Per state, positions in it whose final hidden states ``branch_reads`` returns too; None: none.
    state_reads: list[tuple[int, ...] | None] | None = None
    # Per state, a key that names everything its encoding depends on: an engine that ``keeps_contexts`` keeps the
    # encoded state under it, and a later batch naming it branches its blocks without encoding it again. None:
    # not kept. Keeping a state changes no answer of the batch that encodes it.
    keys: list[Hashable | None] | None = None


@dataclass
class BranchReads:
    """``EngineModel.branch_reads``: the blocks' hidden states as ``branch`` returns them, and per state the final
    hidden states of its ``state_reads`` positions (``[positions, hidden]``; None where it asked for none).
    """

    blocks: torch.Tensor
    states: list[torch.Tensor | None]


@dataclass
class SegmentBatch:
    """Segments of tokens that continue from one another (``EngineModel.segments``).

    Segment ``i`` holds the tokens ``ids[i]`` and continues from segment
    ``parents[i]``, which comes before it; without one it is a root: a state,
    read from nothing. It sees its ancestors and its own tokens, both ways,
    and nothing else, and its positions follow its parent's.
    """

    ids: list[list[int]]
    parents: list[int | None]
    # Per segment, the positions in it whose final hidden states are returned.
    reads: list[tuple[int, ...]]
    # Per segment, the branch adapter its rows run and the first layer that adapts them; None: the backbone alone.
    adapters: list[tuple[str, int] | None] | None = None
    # Per root, its image (and video) inputs.
    media: list[ImageInputs | None] | None = None
    # Per root, a key as ``BranchBatch.keys`` holds them: a state kept under it takes no rows, and one that is not
    # is encoded and kept. A key names the root's reads and adapter too.
    keys: list[Hashable | None] | None = None


class EngineModel(ABC):
    """A backbone loaded on one device.

    ``hidden_states`` says whether ``encode`` returns hidden states at any
    requested exit (an engine that builds the backbone) or the named outputs
    of the graph a batch names (an engine that runs graphs).
    """

    device: torch.device
    device_info: DeviceInfo
    hidden_states: ClassVar[bool] = True
    # Whether ``forward`` runs a batch's ``shared_prefix`` once, as a shared-context tree.
    supports_shared_context: ClassVar[bool] = False
    # The spec an engine that builds the backbone loaded; shared context reads its config.
    spec: ModelSpec | None = None
    # Set at load when every encoder forward returns each row the same alone or in any batch.
    batch_invariant: bool = False
    # The kernel slots without an ``invariant`` variant, when ``EngineOptions.batch_invariant`` loaded it.
    invariant_gaps: tuple[str, ...] = ()
    # The LM head ``generate`` reads, when the spec names one. A tied head is the input embedding.
    lm_head: torch.Tensor | None = None

    @property
    def keeps_contexts(self) -> bool:
        """Whether a branched batch's states may be kept for later batches (``BranchBatch.keys``)."""
        return False

    def release(self, keys: Sequence[Hashable]) -> None:  # noqa: B027 - optional hook
        """Forget the states kept under ``keys``, which no later batch names."""

    @property
    def replays_graphs(self) -> bool:
        """Whether decoder forwards replay captured device graphs."""
        return False

    def replays_shape(
        self, rows: int, width: int, padded: bool, adapter: AdapterGate | None = None
    ) -> bool:
        """Whether a decoder forward of this shape and adapter replays a captured graph or may still capture one."""
        return False

    @property
    def approximate_kernels(self) -> bool:
        """Whether a kernel this model runs is not bit-exact against its reference (``KernelSet``)."""
        return False

    def forward(self, batch: ForwardBatch) -> ForwardOutput:
        """Run a decoder backbone and gather the requested rows (on the device)."""
        raise NotImplementedError(f"{type(self).__name__} has no decoder forward")

    def generate(
        self,
        input_ids: Sequence[Sequence[int]],
        *,
        max_new_tokens: int,
        eos_token_id: int | None,
        pad_token_id: int,
    ) -> list[list[int]]:
        """Greedy new token ids for each row, adapters off, right-padded with ``pad_token_id``.

        ``eos_token_id`` ends a row and is not returned. A model with no ``lm_head`` cannot generate.
        """
        raise NotImplementedError(f"{type(self).__name__} does not generate")

    def encode(self, batch: EncoderBatch) -> EncoderOutput:
        """Run an encoder and return hidden states at the requested exits or graph outputs."""
        raise NotImplementedError(f"{type(self).__name__} has no encoder forward")

    def tree(self, batch: TreeBatch) -> TreeOutput:
        """Run a prefix once and every block from it (decoder backbones with a tree forward)."""
        raise NotImplementedError(f"{type(self).__name__} has no tree forward")

    def branch(self, batch: BranchBatch) -> torch.Tensor:
        """Encode each state once and branch its question blocks from it (backbones with a state-once layout)."""
        raise NotImplementedError(f"{type(self).__name__} has no branched forward")

    def branch_reads(self, batch: BranchBatch) -> BranchReads:
        """``branch``, with the batch's branch adapters routed and its states' ``state_reads`` returned too."""
        raise NotImplementedError(f"{type(self).__name__} reads no state rows")

    @property
    def supports_segments(self) -> bool:
        """Whether ``segments`` runs (the backbone's forward allows it)."""
        return False

    def segments(self, batch: SegmentBatch) -> list[torch.Tensor]:
        """Each segment's read positions, ``[len(reads[i]), hidden]`` (backbones with a segmented forward)."""
        raise NotImplementedError(f"{type(self).__name__} runs no segments")

    @property
    def supports_packed(self) -> bool:
        """Whether ``forward`` runs ``ForwardBatch.packed`` rows back to back (the device's kernels allow it)."""
        return False

    def tower_features(
        self,
        name: str,
        pixel_values: torch.Tensor,
        grids: list[tuple[int, int, int]],
        packed: bool = False,
    ) -> torch.Tensor:
        """A tower's merged features for its inputs (``ImageInputs.features``), on the device.

        ``packed`` lets an engine that ``supports_packed`` attend over all the
        inputs in one variable-length call instead of one call per input, which
        rounds differently: only forwards that merge requests ask for it.
        """
        raise NotImplementedError(f"{type(self).__name__} has no {name} tower")

    @abstractmethod
    def parameter_count(self) -> int: ...

    def memory_bytes(self) -> int:
        return 0

    def max_forward_tokens(self) -> int | None:
        """Most tokens one forward may hold on this device's kernels; None when they set no limit."""
        return None

    def place(self, module: ModuleT) -> ModuleT:
        """A family's own module (a head) on this device, laid out as the backbone is."""
        return module.to(self.device)

    def stop_points(self) -> Sequence[torch.nn.Module]:
        """The layers a forward no job still wants may stop before (the scheduler hooks them); none by default."""
        return ()

    def autocast(self) -> AbstractContextManager[Any]:
        from contextlib import nullcontext

        return nullcontext()

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release device memory."""

    def begin_traffic(self) -> None:  # noqa: B027 - optional hook
        """The startup verification has passed; serving traffic may begin."""


class Engine(ABC):
    """Runs backbones that ``supports`` accepts on an accelerator's devices.

    ``auto_priority`` places the engine in ``--engine auto``'s order, lowest
    first, after the engine a built-in model's table prefers for the device
    class; engines without one (the default) follow, by name. An engine with
    ``auto`` False runs only when named. An engine with ``splits`` True runs a
    model across the devices of ``EngineOptions.split``. ``dtypes`` are
    the ``--dtype`` values it runs: ``auto`` alone for an engine that runs a
    model only in its published precision (a graph's own dtypes); an engine
    that honours any ``DtypePolicy`` lists the others too.
    """

    name: ClassVar[str]
    auto_priority: ClassVar[int | None] = None
    auto: ClassVar[bool] = True
    splits: ClassVar[bool] = False
    dtypes: ClassVar[tuple[str, ...]] = ("auto",)

    @classmethod
    def descriptor(cls) -> dict[str, Any]:
        """Capability descriptor listed in ``/v1/models``: ``auto_priority`` and ``dtypes``, then architectures, outputs, devices.

        An engine's own descriptor extends this one, so every card shows where
        ``auto`` tries the engine.
        """
        return {"auto_priority": cls.auto_priority, "dtypes": list(cls.dtypes)}

    @abstractmethod
    def supports(self, spec: ModelSpec, device: DeviceInfo) -> str | None:
        """None when the engine can run ``spec`` on ``device``, else the reason it cannot."""

    def read(
        self,
        spec: ModelSpec,
        accelerator: Accelerator,
        device: DeviceInfo,
        options: EngineOptions,
    ) -> Callable[[], EngineModel]:
        """The host work of a load (reading the weights), then the device work that finishes it.

        The runtime runs this before it takes the device (``Accelerator.execute``),
        so the other models of the device keep answering while the weights are
        read, and runs the returned callable as device work. By default all of
        ``load`` is device work.
        """
        return partial(self.load, spec, accelerator, device, options)

    @abstractmethod
    def load(
        self,
        spec: ModelSpec,
        accelerator: Accelerator,
        device: DeviceInfo,
        options: EngineOptions,
    ) -> EngineModel: ...


class Accelerator(ABC):
    """Devices of one kind, named on ``--device`` as ``<name>[:N]``.

    ``auto_priority`` places the accelerator in ``--device auto``'s order,
    lowest first; None (the default) serves only devices named explicitly.
    """

    name: ClassVar[str]
    validated: ClassVar[bool]
    auto_priority: ClassVar[int | None] = None

    @classmethod
    def descriptor(cls) -> dict[str, Any]:
        """Capability descriptor listed in ``/v1/models``; per-device facts come from ``capabilities``."""
        return {"validated": cls.validated, "auto_priority": cls.auto_priority}

    @abstractmethod
    def available(self) -> bool: ...

    @abstractmethod
    def devices(self) -> list[DeviceInfo]: ...

    @abstractmethod
    def torch_device(self, device: DeviceInfo) -> torch.device: ...

    @abstractmethod
    def kernels(self, device: DeviceInfo) -> KernelSet: ...

    def capabilities(self, device: DeviceInfo) -> dict[str, bool]:
        return {}

    def golden_reference(self, device: DeviceInfo) -> str | None:
        """Optional hardware reference key; callers own device-class fallback."""
        return f"{self.name}:{device.arch}" if device.arch else None

    def golden_references(self, device: DeviceInfo) -> tuple[str, ...]:
        """The hardware reference keys to try, most specific first; callers own device-class fallback."""
        key = self.golden_reference(device)
        return (key,) if key else ()

    def kernel_target(self, device: DeviceInfo) -> str | None:
        """The device target this accelerator's kernel gates key on, for scoping approximate consent.

        Defaults to ``device.arch`` (CUDA ``sm_90``, ROCm ``gfx942``); an
        accelerator whose kernel gates key on another identifier overrides it
        (an NPU's CANN soc_version, ``accel/npu_soc.py``).
        """
        return device.arch

    def lacks(self, device: DeviceInfo, capability: str) -> str:
        """Why ``device`` can't serve a model that requires ``capability`` (``ModelSpec.requires``), and the remedy."""
        if capability == "float8":
            return f"{device.label}: {FLOAT8_DEVICES}"
        return f"{device.label} lacks {capability}"

    def autocast(
        self, device: DeviceInfo, dtype: str | None
    ) -> AbstractContextManager[Any]:
        from contextlib import nullcontext

        return nullcontext()

    def synchronize(self, device: DeviceInfo) -> None:  # noqa: B027 - optional hook
        """Wait for queued device work."""

    def execute(self, device: DeviceInfo, work: Callable[[], Any]) -> Any:
        """Run device work (loading, forwards, readouts); inline unless the device needs one thread."""
        return work()

    def execute_all(
        self, devices: Sequence[DeviceInfo], work: Callable[[], Any]
    ) -> Any:
        """``execute`` on the first of ``devices``, for a model split across all of them (``vllm_srun.split``)."""
        return self.execute(devices[0], work)

    def device_fault(self, error: BaseException) -> bool:
        """Whether an error from device work left the device unusable until the process restarts.

        Any other error fails only the batch that raised it.
        """
        return False


# ---------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadInfo:
    """A fixed head served on ``/v1/classify``.

    ``kind``: ``sequence`` (softmax distribution), ``scores`` (independent
    sigmoid per label) or ``token`` (spans). ``inputs``: ``text``, ``pair``
    and / or ``grounded``. ``thresholds`` is a packaged operating point (one
    threshold per label); ``window`` the default ``(tokens, overlap)`` for
    ``overflow: window``; ``reduction`` how windows combine when the head
    declares one (``max``, ``span_union``). ``operating_point_sha256`` is the
    digest of the verified policy file the head applies, if any.
    """

    name: str
    kind: HeadKind
    labels: tuple[str, ...]
    inputs: tuple[str, ...] = ("text",)
    default_threshold: float | None = None
    thresholds: tuple[float, ...] | None = None
    overflow: Overflow = "reject"
    window: tuple[int, int] | None = None
    reduction: Reduction | None = None
    operating_point_sha256: str | None = None


@dataclass(frozen=True)
class EmbeddingInfo:
    """What ``/v1/embeddings`` accepts: dimensions and layer exits (the last is the default)."""

    dimensions: tuple[int, ...]
    layers: tuple[int, ...]
    modalities: tuple[str, ...] = ("text",)
    normalized: bool = True
    pooling: str = "mean"
    input_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class RerankInfo:
    """Pair-scorer exits ``(layer, dimension)`` served on ``/v1/rerank``; scores are raw logits."""

    exits: tuple[tuple[int, int], ...]
    default: tuple[int, int]


@dataclass(frozen=True)
class ModelInfo:
    """What ``/v1/models`` reports about a loaded model.

    ``modalities`` are the inputs a decisions request may carry: ``text``, and
    ``image`` for a model that reads a request's ``images``.
    """

    id: str
    family: str
    repo: str | None
    revision: str | None
    model_sha256: str
    manifest_sha256: str
    surfaces: tuple[str, ...]
    question_types: tuple[str, ...]
    limits: dict[str, int]
    licence: str | None
    parameters: int
    dtype: str
    heads: tuple[HeadInfo, ...] = ()
    embedding: EmbeddingInfo | None = None
    rerank: RerankInfo | None = None
    presets: tuple[str, ...] = ()
    modalities: tuple[str, ...] = ("text",)
    # Where a decisions model reads images: ``state`` and, where it reads a question's own images,
    # ``instructions`` and ``criteria``; empty means ``state`` for a model with the image modality.
    image_placements: tuple[str, ...] = ()
    # How ``usage.input_tokens`` counts a request: ``state_once`` when the state counts once;
    # None when each question counts its own copy of the state.
    usage: str | None = None


@dataclass(frozen=True)
class SurfaceRequest:
    """A validated request to one surface of one model.

    ``body`` is the JSON body; the runtime has checked its top-level fields
    and parsed the generic options (deadline, return_meta). The family
    validates everything else in ``plan_surface``. ``part`` marks one entry
    of a decisions batch (``states``): only the whole batch is refused when
    none of its questions is valid.
    """

    surface: str
    body: dict[str, Any]
    deadline: float | None
    return_meta: bool
    received: float
    part: bool = False

    @property
    def options(self) -> dict[str, Any]:
        options = self.body.get("options")
        return options if isinstance(options, dict) else {}


@dataclass
class SurfacePlan(Generic[ItemT]):
    """A rendered request: work items for the scheduler and private assembly state.

    ``run`` receives the items and ``finish_surface`` their results in order.
    """

    surface: str
    items: list[ItemT]
    input_tokens: int
    state: Any = None
    # Planning-time cache observations retain hits until response assembly.
    cache_lookups: dict[int, tuple[bool, Any]] = field(default_factory=dict)


class LoadedModel(ABC, Generic[ItemT, ResultT]):
    """A family's model bound to an engine model, generic over its plan items and their results.

    The runtime calls ``plan_surface`` on the request thread, the scheduler
    calls ``run`` on the model's worker with micro-batches of the plan's
    items, and ``finish_surface`` turns the results into the surface's
    response body: a list in item order, or ``DEADLINE`` when the plan
    expired in the queue; with the result cache an item that expired while
    others were cached is ``DEADLINE`` in the list. Results are shared with
    the cache, so ``finish_surface`` must not mutate them. An item that sets
    ``cache_key`` (a content hash of everything its result depends on) may be
    answered from the per-model result cache instead of a forward. Decision
    families subclass ``plugins.decisions.DecisionModel``, which serves
    ``/v1/decisions`` through their ``plan`` and ``answer``. The golden check
    and the item metrics read every surface through ``golden_values``,
    ``golden_compare`` and ``outcomes``.

    ``batch_invariant``, set at load, says every row's result on this device
    is the same alone or inside any batch (a test must show it); the jobs of
    concurrent requests that are queued together then share batches without
    waiting for the batching window, and their answers never change.
    ``packs_rows`` says ``run`` lays rows back to back with no padding, so
    rows of any lengths share those batches at no extra cost.
    ``packs_merged_rows`` says the same of ``run_approximate``: a forward that
    merges requests then costs the sum of its rows, not its rows times its
    longest, and the planner fills it in arrival order instead of grouping
    rows of like lengths. ``length_cut_tokens`` is the padded tokens a
    merged padded forward must hold before the planner ends it at a row of a
    shorter power-of-two length class (``coalesced``); None never cuts by
    length. ``lane`` sorts items into lanes the planner never mixes in one
    merged forward and the scheduler prices apart (text rows and rows that
    read images, say).
    ``shared_context_default`` is whether the model runs shared-context trees
    when the engine arguments leave ``enable_shared_context`` unset: on only
    where the family's records show no accuracy loss. ``merges_shared_batches``
    says each item names its own shared context (a state-once model's state),
    so one shared-context batch may hold several requests: the batcher then
    packs whole requests into shared forwards.
    ``splits_forwards`` says ``run`` splits a batch over the forward token
    budget itself (a state-once family's branched forwards), so the batcher
    may pack rows costlier than the budget into one batch instead of running
    each alone — only rows whose ``packing_key`` matches (``coalesced`` and
    ``shared_batches`` key over-budget rows by it). A family that sets it
    must bound every pass it runs of such a batch by the forward token
    budget, including replay passes; a family whose passes are bounded only
    by a row count (``TurboDecisions``' replays) must not set it.
    ``packing_key`` returns the key its own grouping dedupes on (a state-once
    family's state key), so the batcher packs over-budget rows together
    exactly when the family encodes them once; None (the default) or a
    mismatch keeps the runs-alone rule.

    ``device_thread`` False says ``run`` never starts a parallel torch op (an
    ONNX Runtime engine with NumPy readouts): the scheduler then calls it on
    the model's worker, or on the request's planning thread while the model is
    idle, instead of handing each batch to the CPU device thread, which saves a
    thread wake-up each way. On any other device each batch still runs through
    the accelerator's ``execute`` (a GPU's device lock).

    ``reads_assets`` says ``plan_surface`` reads a decisions request's
    ``assets`` as the client sent them, with its own asset types, members and
    limits: the runtime then leaves them unchecked (``assets.prepare`` reads
    image assets only).
    ``request_options`` names the request options that ``plan_surface`` reads
    beside the surface's own (``runtime.SURFACE_OPTIONS``); the runtime refuses
    every other one.
    """

    info: ModelInfo
    engine_model: EngineModel
    device_thread: ClassVar[bool] = True
    reads_assets: ClassVar[bool] = False
    request_options: ClassVar[frozenset[str]] = frozenset()
    shared_context_default: ClassVar[bool] = False
    merges_shared_batches: ClassVar[bool] = False
    splits_forwards: ClassVar[bool] = False
    length_cut_tokens: ClassVar[int | None] = None
    batch_invariant: bool = False
    packs_rows: bool = False
    packs_merged_rows: bool = False
    # Opt selected online jobs into their released, padded forwards. The
    # scheduler checks serving limits before running any part of such a job.
    strict_batches: Callable[[list[ItemT]], bool] | None = None
    # Planning can run a forward (a family that generates text while it plans).
    plans_run_forwards: bool = False

    @abstractmethod
    def plan_surface(self, surface: str, request: SurfaceRequest) -> SurfacePlan[ItemT]:
        """Validate and render a request; per-item failures stay in the plan."""

    def plan_cached_surface(
        self,
        surface: str,
        request: SurfaceRequest,
        lookup: Callable[[str], tuple[bool, Any]],
    ) -> SurfacePlan[ItemT]:
        """Plan with optional early result lookup; the default preserves ordinary planning.

        A family may skip materialization on a hit and retain its lookup in
        ``SurfacePlan.cache_lookups`` by item position. Miss items must be ready
        for the scheduler. Reference/golden requests use ``plan_surface``.
        """
        return self.plan_surface(surface, request)

    @abstractmethod
    def run(self, items: list[ItemT]) -> list[ResultT]:
        """One forward over ``items`` in order; per item its readout (decisions: option logits)."""

    def run_shared(self, items: list[ItemT], shared_prefix: int) -> list[ResultT]:
        """``run`` for a shared-context batch: the items' first ``shared_prefix`` tokens run once.

        Only a family whose ``shared_context`` returns positive prefixes runs
        such batches (decoders, as one tree: see ``ForwardBatch``).
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no shared-context forward"
        )

    def run_approximate(self, items: list[ItemT]) -> list[ResultT]:
        """``run`` for a batch that merges concurrent requests, where a family may trade exactness for speed."""
        return self.run(items)

    @abstractmethod
    def finish_surface(
        self, plan: SurfacePlan[ItemT], results: Results[ResultT]
    ) -> dict[str, Any]:
        """The response body without ``model``, ``usage`` and ``meta`` (the runtime adds those)."""

    def golden_values(self, surface: str, response: dict[str, Any]) -> dict[str, Any]:
        """A golden response's comparable values by stable key; by default its numbers (``readiness.flatten``).

        The golden check requires two runs to give equal values, and these are
        what ``tools/golden_answers.py`` records as the reference.
        """
        from ..supervision.readiness import flatten

        return flatten(surface, response)

    def golden_compare(
        self,
        surface: str,
        values: dict[str, Any],
        reference: dict[str, Any],
        tolerance: float,
    ) -> tuple[int, int] | None:
        """(checked, matched) of golden values against the device class's reference, or None if they are malformed.

        ``reference`` is empty when none is recorded, which checks nothing.
        By default every value must be a finite number, and each reference
        value is matched within ``tolerance`` by the value of its key.
        """
        from ..supervision.readiness import compare_numbers

        return compare_numbers(values, reference, tolerance)

    def outcomes(self, surface: str, body: dict[str, Any]) -> Iterable[tuple[str, str]]:
        """(type, outcome) of each item of a finished response body, for the runtime's item metrics.

        The outcome is ``answered`` or the item's error code; a surface that
        reports no items (the default) counts nothing.
        """
        return ()

    def forward_token_budget(self) -> int | None:
        """Most padded tokens one forward may hold; None when nothing limits it."""
        return None

    def lane(self, item: ItemT) -> str:
        """The lane of an item: merged forwards hold one lane's rows, and each lane keeps its own cost per token."""
        return "text"

    def coalesced_token_budget(self, lane: str = "text") -> int | None:
        """Most tokens a forward that merges requests of ``lane`` should hold; None leaves it to ``--max-num-batched-tokens``.

        A family whose forwards take long per token keeps merged forwards short this way, so a full queue is
        answered over several forwards in expected-finish order instead of in one long one.
        """
        return None

    def calibration_items(self, rows: int, row_tokens: int) -> list[ItemT] | None:
        """``rows`` text items of about ``row_tokens`` tokens each that ``run_approximate`` can time, or None.

        The startup calibration (``scheduler.calibration``) times merged
        forwards of these to choose the batch limits a model leaves to the
        runtime; a model that returns None keeps its device class's limits.
        """
        return None

    def shared_context(
        self, items: list[ItemT], token_budget: int | None
    ) -> int | None:
        """How a job's items share context when shared context is enabled.

        A positive value runs them through ``run_shared(items, value)``,
        0 batches them as usual, and None lets the scheduler find the common
        token prefix of decision items itself.
        """
        return None

    def context_split(
        self, items: list[ItemT], token_budget: int
    ) -> list[tuple[list[int], int]] | None:
        """How a shared-context request over ``token_budget`` runs in several forwards, or None to keep it whole.

        Each forward is its item indices and the tokens it holds, in the order
        they should run. For a model that keeps an encoded context between
        forwards (``EngineModel.keeps_contexts``), so that splitting a request
        costs nothing: only the forward that encodes a context counts its
        tokens (an item's ``cost`` spreads them over the request instead), and
        other requests run in between.
        """
        return None

    def packing_key(self, item: ItemT) -> Hashable | None:
        """What lets this row share a batch when the batch outgrows the budget.

        None (the default): the row runs alone when costlier than the forward
        token budget, whatever ``splits_forwards`` says. A family whose
        ``splits_forwards`` is True overrides this with the key its own
        grouping dedupes on (a state-once family's state key), so the batcher
        packs over-budget rows together exactly when the family encodes them
        once; rows of a different key still run alone.
        """
        return None

    def exact_batches(self, items: list[ItemT]) -> list[list[int]] | None:
        """How the released runtime splits one request's items into forwards (indices into ``items``).

        None (the default) is one padded batch, split only by the forward
        token budget. A family whose released runtime batches otherwise (for
        example in fixed physical batches) returns its split, which the golden
        check runs.
        """
        return None

    def close(self) -> None:
        self.engine_model.close()


class ModelFamily(ABC):
    """A model format's task contract: recognise, verify, describe and load its packages.

    ``builtin_table`` names the module whose ``MODELS`` lists the family's
    pinned first-party models (``registry.tables.common.BuiltinModel``), which
    the runtime resolves by name and gates on their recorded golden answers
    (``registry.builtin``). ``fixture_writer`` names the module that writes the
    family's tiny random-weight packages for tests and the CPU E2E profile:
    ``write_fixture(output, variant, seed)`` and ``VARIANTS``, the first the
    default. Both are imported only when first needed.
    """

    name: ClassVar[str]
    surfaces: ClassVar[frozenset[str]]
    builtin_table: ClassVar[str | None] = None
    fixture_writer: ClassVar[str | None] = None

    @classmethod
    def descriptor(cls) -> dict[str, Any]:
        """Capability descriptor listed in ``/v1/models``: surfaces and package formats."""
        return {"surfaces": sorted(cls.surfaces)}

    def __init__(self, options: RegistryOptions | None = None):
        self.options = options or RegistryOptions()

    @abstractmethod
    def detect(self, package: PackageRef) -> bool:
        """Cheap ownership test; reads the package pointer only."""

    def fetch(self, package: PackageRef) -> PackageRef:
        """Download the files this family loads when the resolver could not know them.

        The resolver fetches a built-in entry's pinned files or a manifest's
        files; a Hub package with neither arrives with its pointer files only,
        and a family that serves such packages downloads its inventory here
        (``registry.resolve.fetch``). Verification still follows.
        """
        return package

    @abstractmethod
    def verify(self, package: PackageRef) -> VerifiedPackage:
        """Check every packaged byte; must not import or execute package code."""

    @abstractmethod
    def describe(self, package: VerifiedPackage) -> ModelSpec: ...

    @abstractmethod
    def load(
        self, package: VerifiedPackage, spec: ModelSpec, engine_model: EngineModel
    ) -> LoadedModel[Any, Any]: ...

    def golden(self, package: VerifiedPackage) -> list[dict[str, Any]]:
        """Golden requests (``{surface, body, expected}``, ``expected`` by device class) that gate readiness."""
        return []

    def kernel_choices(
        self, package: VerifiedPackage, device: DeviceInfo
    ) -> dict[str, Any]:
        """Autotuned-kernel configurations this family recorded for the model on the device's class.

        The runtime pins a built-in model's recorded choices itself; a family
        overrides this only for packages that carry their own.
        """
        return {}


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------


@dataclass
class Job:
    """One request's rendered items waiting for execution.

    Jobs submitted together for one model (a bundle's tasks) share a
    ``group``. A ``reference`` job (the golden check) runs alone, in its
    released forwards, whatever the model's engine arguments. An ``alone``
    job comes from the only request the runtime is serving: no other request
    is on its way to join it, so it does not hold the batching window.
    """

    items: list[WorkItem]
    deadline: float | None
    enqueued: float
    payload: Any = None
    group: int | None = None
    reference: bool = False
    alone: bool = False
    # Unlike a golden reference, a strict online job must fit all serving limits.
    strict: bool = False


@dataclass
class Batch:
    """Items from one or more jobs that run as one forward, in order.

    ``shared_prefix`` > 0 (shared context): the items' common prefix length, run once;
    on a model that ``merges_shared_batches``, each item's own context runs once.
    ``exact`` False marks a batch that merges concurrent requests (``LoadedModel.run_approximate``).
    ``lane`` is the ``LoadedModel.lane`` of its items when it merges requests.
    ``sub`` holds the batches of a turn that merges several lanes (``parts`` is
    then their union): each runs as its own forward and its rows are answered
    as soon as it ran. ``tokens`` is what one forward of a split request holds
    (``LoadedModel.context_split``); None counts its items' costs.
    """

    parts: list[tuple[Job, list[int]]]
    shared_prefix: int = 0
    exact: bool = True
    lane: str = "text"
    sub: tuple[Batch, ...] = ()
    tokens: int | None = None

    def items(self) -> list[WorkItem]:
        return [job.items[index] for job, indices in self.parts for index in indices]
