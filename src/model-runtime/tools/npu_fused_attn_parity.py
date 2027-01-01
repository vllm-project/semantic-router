"""The fused attention slot against the eager reference on one NPU, op level.

    python tools/npu_fused_attn_parity.py --device npu:0 --output attn-parity.json

No model downloads or package code are used. Inputs are generated on CPU from a
fixed seed at the readout's shape (16 heads / 4 KV heads / head_dim 256 / BF16,
non-causal, KV already expanded as the masked forward passes it). Each length
runs four calls:

- ``reference_broadcast_mask``: ``sdpa_ref`` with the ``[1,1,1,S]`` all-True
  mask the decisions forward passes; at 32k the math path asks for the
  ``[heads, S, S]`` score matrix and fails to allocate.
- ``reference_no_mask``: ``sdpa_ref`` with no mask (the eager op's fused path).
- ``reference_key_mask``: ``sdpa_ref`` with an explicit ``[S,S]`` all-True mask.
- ``slot``: ``npu_fused.sdpa`` with the broadcast mask, normalized to no mask.

A failed allocation is evidence, not a probe failure: exit 1 means the slot
failed or any call returned a non-finite value. ``--numeric-length`` also
compares the four outputs at a short length.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_srun.accel import npu_fused, npu_soc
from vllm_srun.accel.kernels import sdpa_ref

HEADS = 16
KV_HEADS = 4
HEAD_DIM = 256
SCALE = HEAD_DIM**-0.5
DEFAULT_LENGTHS = (4096, 8192, 16384, 32768)


def parse_lengths(spec: str) -> tuple[int, ...]:
    values = tuple(int(part) for part in spec.split(",") if part.strip())
    if not values or min(values) < 1:
        raise ValueError("lengths must be positive integers separated by commas")
    return values


def make_inputs(
    length: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed-seed CPU randn cast to ``dtype``; KV expanded to ``heads`` like the masked forward."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    query = torch.randn(1, heads, length, head_dim, generator=generator).to(dtype)
    key = torch.randn(1, kv_heads, length, head_dim, generator=generator).to(dtype)
    value = torch.randn(1, kv_heads, length, head_dim, generator=generator).to(dtype)
    groups = heads // kv_heads
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    return query.to(device), key.to(device), value.to(device)


def broadcast_mask(length: int, device: torch.device) -> torch.Tensor:
    """The ``[1,1,1,S]`` all-True mask ``noncausal_masks`` hands the readout."""
    return torch.ones(1, 1, 1, length, dtype=torch.bool, device=device)


def key_mask(length: int, device: torch.device) -> torch.Tensor:
    """An explicit ``[S,S]`` all-True mask: the shape a real key mask has."""
    return torch.ones(length, length, dtype=torch.bool, device=device)


def max_abs_delta(left: torch.Tensor, right: torch.Tensor) -> float:
    value = float((left.float() - right.float()).abs().max().item())
    return float(f"{value:.6g}")


def run_case(call: Callable[[], torch.Tensor], repeats: int) -> dict[str, Any]:
    """Warm up, time ``repeats`` calls, report the median, peak HBM and finiteness."""
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
    try:
        call()
        torch.npu.synchronize()
        seconds = []
        for _ in range(repeats):
            torch.npu.synchronize()
            started = time.monotonic()
            call()
            torch.npu.synchronize()
            seconds.append(time.monotonic() - started)
        peak = torch.npu.max_memory_allocated() / 2**30
        finite = bool(torch.isfinite(call()).all().item())
        return {
            "s": round(statistics.median(seconds), 4),
            "peak_gib": round(peak, 2),
            "finite": finite,
        }
    except Exception as error:
        return {"error": f"{type(error).__name__}: {str(error)[:160]}"}


def reference_call(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None,
) -> Callable[[], torch.Tensor]:
    """``sdpa_ref`` with ``mask`` bound, for ``run_case``."""
    return lambda: sdpa_ref(
        query, key, value, mask, scale=SCALE, is_causal=False, enable_gqa=False
    )


def slot_call(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None,
) -> Callable[[], torch.Tensor]:
    """``npu_fused.sdpa`` with ``mask`` bound, for ``run_case``."""
    return lambda: npu_fused.sdpa(
        query, key, value, mask, scale=SCALE, is_causal=False, enable_gqa=False
    )


def compare_numeric(length: int, seed: int, device: torch.device) -> dict[str, Any]:
    """The four calls at ``length`` and their max|delta| against the slot."""
    query, key, value = make_inputs(
        length, HEADS, KV_HEADS, HEAD_DIM, torch.bfloat16, seed, device
    )
    broadcast = broadcast_mask(length, device)
    explicit = key_mask(length, device)

    def reference(mask: torch.Tensor | None) -> torch.Tensor:
        return sdpa_ref(
            query, key, value, mask, scale=SCALE, is_causal=False, enable_gqa=False
        )

    slot_out = npu_fused.sdpa(
        query, key, value, broadcast, scale=SCALE, is_causal=False, enable_gqa=False
    )
    no_mask = reference(None)
    keyed = reference(explicit)
    broadcasted = reference(broadcast)
    torch.npu.synchronize()
    return {
        "length": length,
        "slot_vs_reference_no_mask": max_abs_delta(slot_out, no_mask),
        "slot_vs_reference_key_mask": max_abs_delta(slot_out, keyed),
        "slot_vs_reference_broadcast_mask": max_abs_delta(slot_out, broadcasted),
        "reference_key_mask_vs_no_mask": max_abs_delta(keyed, no_mask),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--lengths", default=",".join(str(length) for length in DEFAULT_LENGTHS)
    )
    parser.add_argument("--numeric-length", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} exists")
    if args.repeats < 2 or args.numeric_length < 1:
        parser.error("repeats must be >=2 and numeric-length must be >=1")
    try:
        lengths = parse_lengths(args.lengths)
    except ValueError as error:
        parser.error(str(error))
    if not args.device.startswith("npu"):
        parser.error("requires an Ascend NPU device")
    try:
        import torch_npu  # registers torch.npu
    except Exception as error:
        parser.error(f"torch_npu is not importable: {error}")
    if not torch.npu.is_available():
        parser.error("no NPU is available")
    device = torch.device(args.device)
    index = device.index if device.index is not None else 0
    torch.npu.set_device(index)
    properties = torch.npu.get_device_properties(index)
    name = getattr(properties, "name", None) or torch.npu.get_device_name(index)
    result: dict[str, Any] = {
        "schema": "model-runtime-npu-fused-attention-parity/1",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "device": name,
        "soc": npu_soc.of(name),
        "torch": torch.__version__,
        "torch_npu": getattr(torch_npu, "__version__", None),
        "shape": {
            "heads": HEADS,
            "kv_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "dtype": str(torch.bfloat16),
        },
        "input_generation": (
            f"CPU float32 torch.randn(seed={args.seed}), cast to bfloat16, "
            "KV repeat_interleave to heads, copied to the device"
        ),
        "calls": {
            "reference_broadcast_mask": "sdpa_ref(q, k, v, [1,1,1,S] all True)",
            "reference_no_mask": "sdpa_ref(q, k, v, None)",
            "reference_key_mask": "sdpa_ref(q, k, v, [S,S] all True)",
            "slot": "npu_fused.sdpa(q, k, v, [1,1,1,S] all True)",
        },
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    result["numeric"] = compare_numeric(args.numeric_length, args.seed, device)
    print(json.dumps({"numeric": result["numeric"]}), flush=True)

    rows = []
    slot_failed = False
    nonfinite = False
    for length in lengths:
        query, key, value = make_inputs(
            length, HEADS, KV_HEADS, HEAD_DIM, torch.bfloat16, args.seed, device
        )
        broadcast = broadcast_mask(length, device)
        cases: dict[str, Any] = {
            "reference_no_mask": run_case(
                reference_call(query, key, value, None), args.repeats
            ),
            "slot": run_case(slot_call(query, key, value, broadcast), args.repeats),
        }
        explicit = key_mask(length, device)
        cases["reference_key_mask"] = run_case(
            reference_call(query, key, value, explicit), args.repeats
        )
        del explicit
        torch.npu.empty_cache()
        cases["reference_broadcast_mask"] = run_case(
            reference_call(query, key, value, broadcast), args.repeats
        )
        row = {"seq": length, "cases": cases}
        rows.append(row)
        print(json.dumps(row), flush=True)
        slot_failed = slot_failed or "error" in cases["slot"]
        nonfinite = nonfinite or any(
            case.get("finite") is False for case in cases.values()
        )
        del query, key, value, broadcast
        torch.npu.empty_cache()
    result["lengths"] = rows
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 1 if slot_failed or nonfinite else 0


if __name__ == "__main__":
    raise SystemExit(main())
