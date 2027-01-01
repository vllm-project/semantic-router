"""Reproducible NPU parity check for the branched attention FIA TND path.

Runs on an Ascend NPU with ``torch_npu`` and compares the FIA TND wrapper
(``accel/npu_attention._fused_infer_attention``) against the branched
attention's per-segment SDPA path (``branch._sdpa_attention`` with the fused
dispatch disabled) for fixed-seed short equal-length causal, short-Q/long-K
causal, and non-causal segments.

The op wrapper is called directly so the check also runs on unmeasured SoCs;
the production ``npu_attention.attention`` rollout gate is left unchanged.

    python tools/npu_branch_attention_parity.py --device npu:0 --output parity.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_srun.accel import npu_attention, npu_soc
from vllm_srun.engines.native.models import branch

HEADS = 16
KV_HEADS = 4
HEAD_DIM = 256
SCALE = HEAD_DIM**-0.5
DEFAULT_TOLERANCE = 0.02
CASES = (
    ("short_equal_causal", 64, 64, True),
    ("short_q_long_k_causal", 17, 4096, True),
    ("non_causal", 17, 4096, False),
)


def make_inputs(
    query_len: int,
    key_len: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed-seed CPU randn cast to BF16, copied to ``device`` in branch TND layout."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    query = torch.randn(query_len, HEADS, HEAD_DIM, generator=generator).to(
        torch.bfloat16
    )
    key = torch.randn(key_len, KV_HEADS, HEAD_DIM, generator=generator).to(
        torch.bfloat16
    )
    value = torch.randn(key_len, KV_HEADS, HEAD_DIM, generator=generator).to(
        torch.bfloat16
    )
    return query.to(device), key.to(device), value.to(device)


def max_abs_delta(left: torch.Tensor, right: torch.Tensor) -> float:
    value = float((left.float() - right.float()).abs().max().item())
    return float(f"{value:.6g}")


def sdpa_segment(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    causal: bool,
    scale: float,
    groups: int,
) -> torch.Tensor:
    """The branch's SDPA path for one segment, with the fused dispatch disabled."""
    original = npu_attention.attention

    def disabled(*_args: Any, **_kwargs: Any) -> None:
        return None

    npu_attention.attention = disabled
    try:
        return branch._sdpa_attention(
            query,
            key,
            value,
            [0, query.shape[0]],
            [0, key.shape[0]],
            causal=causal,
            scale=scale,
            groups=groups,
        )
    finally:
        npu_attention.attention = original


def run_case(
    name: str,
    query_len: int,
    key_len: int,
    causal: bool,
    *,
    seed: int,
    tolerance: float,
    device: torch.device,
) -> dict[str, Any]:
    query, key, value = make_inputs(query_len, key_len, seed, device)
    op = npu_attention._op()
    result: dict[str, Any] = {
        "name": name,
        "query_len": query_len,
        "key_len": key_len,
        "causal": causal,
    }
    if op is None:
        result["error"] = "no torch_npu.npu_fused_infer_attention_score"
        return result
    try:
        fused = npu_attention._fused_infer_attention(
            op, query, key, value, causal=causal, scale=SCALE
        )
        sdpa = sdpa_segment(
            query,
            key,
            value,
            causal=causal,
            scale=SCALE,
            groups=HEADS // KV_HEADS,
        )
        torch.npu.synchronize()
        delta = max_abs_delta(fused, sdpa)
        finite = bool(
            torch.isfinite(fused).all().item() and torch.isfinite(sdpa).all().item()
        )
        result.update(
            max_abs_delta=delta,
            finite=finite,
            within_tolerance=finite and delta <= tolerance,
        )
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {str(error)[:160]}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} exists")
    if args.tolerance <= 0:
        parser.error("tolerance must be positive")
    if not args.device.startswith("npu"):
        parser.error("requires an Ascend NPU device")
    try:
        import torch_npu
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
        "schema": "model-runtime-npu-branch-attention-parity/1",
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
            "scale": SCALE,
        },
        "input_generation": (
            f"CPU float32 torch.randn(seed={args.seed}), cast to bfloat16, "
            "copied to the device"
        ),
        "probe": (
            "npu_attention._fused_infer_attention vs branch._sdpa_attention SDPA path"
        ),
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tolerance": args.tolerance,
        "cases": [
            run_case(
                name,
                query_len,
                key_len,
                causal,
                seed=args.seed,
                tolerance=args.tolerance,
                device=device,
            )
            for name, query_len, key_len, causal in CASES
        ],
    }
    result["passed"] = all(case.get("within_tolerance") for case in result["cases"])
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
