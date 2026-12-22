"""Fine-tune and evaluate a d3 package (runs inside the GPU container).

Standalone: needs only torch, transformers, peft, safetensors and the d3
package itself (``d3_runtime``). Items are jsonl rows
``{id, state, question, label}`` (question in the package's own format).

    train: LoRA on the language-model linear layers plus the 255-way readout,
           cross-entropy on the label option, 10% of the train items held back
           to choose the epoch. The result is a full package directory
           (symlinks for unchanged files, merged weights, new readout), so the
           stock ``d3_server.py`` serves it unchanged.
    eval:  per-item log-loss and top-1 of a package on items.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path


def load_d3(root: str, device: str = "cuda:0"):
    sys.path.insert(0, root)
    import d3_runtime as rt

    rt.d3_fast = None  # plain path: differentiable, no kernel substitution
    rt.fast_module = lambda r: (_ for _ in ()).throw(RuntimeError("fast path off"))
    return rt.D3(Path(root), device=device)


def read_items(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


def encode(d3, items):
    """Token sequences, option counts and label indices of items."""
    seqs, counts, labels, ok = [], [], [], []
    for it in items:
        prep = d3.prepare(it["state"], {"q": it["question"]})
        if "q" not in prep.sequences:
            continue
        keys = prep.questions["q"].keys
        if it["label"] not in keys:
            continue
        seqs.append(prep.sequences["q"])
        counts.append(len(keys))
        labels.append(keys.index(it["label"]))
        ok.append(it)
    return seqs, counts, labels, ok


def hidden_last(d3, ids, mask, checkpoint: bool):
    import torch
    from torch.utils.checkpoint import checkpoint as ckpt

    enc = d3.encoder
    model = enc.language_model
    embeds = d3.backbone.get_input_embeddings()(ids)
    rows, width = mask.shape
    ramp = torch.arange(width, device=embeds.device).view(1, 1, -1).expand(4, rows, -1)
    text_positions, mrope = ramp[0], ramp[1:]
    rope = model.rotary_emb(embeds, mrope)
    keys = mask.bool()[:, None, None, :]
    scan = enc.recurrent_mask(
        config=model.config,
        inputs_embeds=embeds,
        attention_mask=mask,
        past_key_values=None,
        position_ids=text_positions,
    )
    hidden = embeds
    for layer, softmax in enc.stack:
        m = keys if softmax else scan

        def fn(h, layer=layer, m=m):
            return layer(
                h,
                position_embeddings=rope,
                attention_mask=m,
                position_ids=text_positions,
                past_key_values=None,
                use_cache=False,
            )

        hidden = ckpt(fn, hidden, use_reentrant=False) if checkpoint else fn(hidden)
    return model.norm(hidden)[:, -1]


def batch_logits(d3, seqs, counts, readout, checkpoint=False):
    import torch
    from d3_runtime import MAX_OPTIONS, sdpa_backends

    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), d3.pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, width - len(s) :] = torch.as_tensor(s, dtype=torch.long)
        mask[i, width - len(s) :] = 1
    ids, mask = ids.to(d3.device), mask.to(d3.device)
    with sdpa_backends(d3.device):
        h = hidden_last(d3, ids, mask, checkpoint)
    logits = h.float() @ readout.T
    limit = torch.as_tensor(counts, device=d3.device)[:, None]
    invalid = torch.arange(MAX_OPTIONS, device=d3.device)[None] >= limit
    return logits.masked_fill(invalid, float("-inf"))


def evaluate(d3, items, bs: int = 8) -> list[dict]:
    import torch

    seqs, counts, labels, ok = encode(d3, items)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = {}
    readout = d3.readout.float()
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idx = order[s : s + bs]
            lg = batch_logits(
                d3, [seqs[i] for i in idx], [counts[i] for i in idx], readout
            )
            lp = torch.log_softmax(lg / d3.temperature, dim=-1)
            for j, i in enumerate(idx):
                row = lp[j, : counts[i]]
                out[i] = {
                    "id": ok[i]["id"],
                    "loss": float(-row[labels[i]]),
                    "correct": int(int(row.argmax()) == labels[i]),
                    "n": counts[i],
                }
    return [out[i] for i in range(len(seqs))]


def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "loss": sum(r["loss"] for r in rows) / max(n, 1),
        "acc": sum(r["correct"] for r in rows) / max(n, 1),
    }


def cmd_eval(a):
    d3 = load_d3(a.pkg)
    rows = evaluate(d3, read_items(a.data))
    Path(a.out).write_text(json.dumps({"summary": summarize(rows), "rows": rows}))
    print(json.dumps(summarize(rows)))


# ------------------------------------------------------------------ train
TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"


def lora_modules(model):
    return {
        n: m
        for n, m in model.named_modules()
        if hasattr(m, "lora_A") and hasattr(m, "base_layer")
    }


def save_adapter(dst: str, lora, readout, note: dict, *, rank: int, alpha: int) -> Path:
    """Write the LoRA adapter (+ readout) as the portable training artifact."""
    from safetensors.torch import save_file

    ad = Path(dst) / "adapter"
    ad.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for n, m in lora.items():
        tensors[f"{n}.lora_A.weight"] = (
            m.lora_A["default"].weight.detach().cpu().contiguous()
        )
        tensors[f"{n}.lora_B.weight"] = (
            m.lora_B["default"].weight.detach().cpu().contiguous()
        )
    tensors["readout.weight"] = readout.detach().cpu().contiguous()
    save_file(tensors, str(ad / "adapter_model.safetensors"), metadata={"format": "pt"})
    (ad / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": alpha,
                "lora_dropout": 0.05,
                "target_modules": list(TARGETS),
                "base_model_name_or_path": note.get("base"),
                "format": "d3-lora-adapter/1",
            },
            indent=1,
        )
    )
    (ad / "ft_note.json").write_text(json.dumps(note, indent=1))
    return ad


def save_package(d3, src: str, dst: str, lora, readout, note: dict):
    """Merge LoRA into a serveable package (d3_server loads full packages).

    Also writes ``dst/adapter/`` so versions travel as small adapters; the merged
    package is what the stock server serves today.
    """
    from safetensors.torch import load_file, save_file

    dst_p, src_p = Path(dst), Path(src)
    dst_p.mkdir(parents=True, exist_ok=True)
    skip = {
        "model.safetensors.index.json",
        "readout.safetensors",
        "MODEL_MANIFEST.json",
        "adapter",
        "ft_note.json",
    }
    for f in src_p.iterdir():
        if f.name in skip or f.name.startswith("model-") or f.name.startswith("."):
            continue
        t = dst_p / f.name
        if t.exists() or t.is_symlink():
            t.unlink()
        os.symlink(f.resolve(), t)
    idx = json.loads((src_p / "model.safetensors.index.json").read_text())
    deltas = {}
    for n, m in lora.items():
        scale = m.scaling["default"]
        delta = (
            m.lora_B["default"].weight.float() @ m.lora_A["default"].weight.float()
        ) * scale
        deltas[n + ".weight"] = delta.cpu()
    for shard in sorted(set(idx["weight_map"].values())):
        t = load_file(str(src_p / shard))
        for k in list(t):
            if k in deltas:
                t[k] = (t[k].float() + deltas.pop(k)).to(t[k].dtype)
        save_file(t, str(dst_p / shard), metadata={"format": "pt"})
    assert not deltas, f"unmatched lora weights: {list(deltas)[:3]}"
    (dst_p / "model.safetensors.index.json").write_text(json.dumps(idx))
    old = load_file(str(src_p / "readout.safetensors"))["weight"]
    save_file(
        {"weight": readout.detach().cpu().to(old.dtype).contiguous()},
        str(dst_p / "readout.safetensors"),
        metadata={"format": "pt"},
    )
    (dst_p / "ft_note.json").write_text(json.dumps(note))
    save_adapter(
        dst,
        lora,
        readout,
        note,
        rank=int(note.get("rank") or 16),
        alpha=int(note.get("lora_alpha") or 32),
    )


def cmd_train(a):
    import torch
    from peft import LoraConfig, inject_adapter_in_model

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    items = read_items(a.data)
    inner = (
        lambda it: int(hashlib.sha256(("val" + it["id"]).encode()).hexdigest()[:8], 16)
        / 0xFFFFFFFF
        < 0.1
    )
    val = [i for i in items if inner(i)]
    tr = [i for i in items if not inner(i)]
    d3 = load_d3(a.base)
    t0 = time.time()
    cfg = LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=TARGETS
    )
    inject_adapter_in_model(cfg, d3.backbone)
    lora = lora_modules(d3.backbone)
    params = []
    for m in lora.values():
        for p in list(m.lora_A["default"].parameters()) + list(
            m.lora_B["default"].parameters()
        ):
            p.requires_grad_(True)
            params.append(p)
    readout = torch.nn.Parameter(d3.readout.float().clone())
    seqs, counts, labels, ok = encode(d3, tr)
    vs, vc, vl, vok = encode(d3, val)
    print(
        f"train {len(seqs)} val {len(vs)} lora modules {len(lora)} params {sum(p.numel() for p in params)/1e6:.1f}M",
        flush=True,
    )
    opt = torch.optim.AdamW(
        [{"params": params, "lr": a.lr}, {"params": [readout], "lr": a.lr_readout}],
        weight_decay=0.0,
    )
    steps = max(1, a.epochs * math.ceil(len(seqs) / a.bs))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1.0, (s + 1) / max(1, int(0.05 * steps)))
        * 0.5
        * (1 + math.cos(math.pi * min(s, steps) / steps)),
    )

    def val_loss():
        d3.backbone.eval()
        tot, correct = 0.0, 0
        with torch.no_grad():
            order = sorted(range(len(vs)), key=lambda i: len(vs[i]))
            for s in range(0, len(order), 8):
                idx = order[s : s + 8]
                lg = batch_logits(
                    d3, [vs[i] for i in idx], [vc[i] for i in idx], readout
                )
                lp = torch.log_softmax(lg, dim=-1)
                for j, i in enumerate(idx):
                    tot += float(-lp[j, vl[i]])
                    correct += int(int(lp[j, : vc[i]].argmax()) == vl[i])
        return tot / max(len(vs), 1), correct / max(len(vs), 1)

    v0 = val_loss()
    best = {"loss": v0[0], "epoch": 0, "lora": None, "readout": None}
    print(f"epoch 0 val loss {v0[0]:.4f} acc {v0[1]:.3f}", flush=True)
    d3.backbone.train()
    for ep in range(1, a.epochs + 1):
        order = list(range(len(seqs)))
        rng.shuffle(order)
        order.sort(
            key=lambda i: len(seqs[i]) // 64
        )  # near-equal lengths per batch, shuffled blocks
        blocks = [order[s : s + a.bs] for s in range(0, len(order), a.bs)]
        rng.shuffle(blocks)
        tot = 0.0
        for b in blocks:
            lg = batch_logits(
                d3,
                [seqs[i] for i in b],
                [counts[i] for i in b],
                readout,
                checkpoint=True,
            )
            y = torch.as_tensor([labels[i] for i in b], device=d3.device)
            loss = torch.nn.functional.cross_entropy(lg, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*params, readout], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tot += float(loss) * len(b)
        vl_, va = val_loss()
        d3.backbone.train()
        print(
            f"epoch {ep} train loss {tot/len(seqs):.4f} val loss {vl_:.4f} acc {va:.3f} t={time.time()-t0:.0f}s",
            flush=True,
        )
        if vl_ < best["loss"] - 1e-4:
            best = {
                "loss": vl_,
                "epoch": ep,
                "lora": {
                    n: (
                        m.lora_A["default"].weight.detach().clone(),
                        m.lora_B["default"].weight.detach().clone(),
                    )
                    for n, m in lora.items()
                },
                "readout": readout.detach().clone(),
            }
    if best["lora"] is None:
        print("no epoch beat the starting point; saving nothing", flush=True)
        Path(a.out + ".rejected").write_text(
            json.dumps({"val0": v0, "reason": "no improvement on inner validation"})
        )
        return
    for n, m in lora.items():
        m.lora_A["default"].weight.data.copy_(best["lora"][n][0])
        m.lora_B["default"].weight.data.copy_(best["lora"][n][1])
    note = {
        "base": a.base,
        "epoch": best["epoch"],
        "val_loss": best["loss"],
        "val_loss0": v0[0],
        "n_train": len(seqs),
        "seconds": time.time() - t0,
        "rank": a.rank,
        "lora_alpha": 2 * a.rank,
        "artifact": "lora_adapter+merged_package",
    }
    save_package(d3, a.base, a.out, lora, best["readout"], note)
    print(
        f"saved {a.out} (+ adapter/) epoch {best['epoch']} in {time.time()-t0:.0f}s",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--pkg", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--base", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument(
        "--bs", type=int, default=2
    )  # shared-GPU safe default; raise when alone on a card
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--lr-readout", dest="lr_readout", type=float, default=2e-5)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"eval": cmd_eval, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
