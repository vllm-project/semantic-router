"""The release's box and track definitions, verbatim (``vllm-sr/mobius-1`` remote code at ``ab55407e``).

Each definition below is the release's source text byte for byte, under the
module it comes from (``tests/test_mobius_boxes.py`` checks every digest):
how a box or track question becomes branches, how a video's frames become
windows and moments, and how four edge distributions become a box and its
confidence (``decide``, through the vendored ``mobius_boxes``). ``B`` is the
vendored ``mobius_boxes`` and ``P`` the release's ``mobius_prompt``
(``describe``). ``VIDEO_LINE`` is ``modeling_mobius``'s at ``76755262``, the
six-extension release, which reads a box ``at`` a time of a video through the
track package. The file is excluded from formatting and type checks to stay
byte for byte.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from . import mobius_boxes as B
from . import mobius_prompt as P

# mobius_ext_boxes.py
EXTS = ("box", "track")

RATES = (1, 2)

WINDOW_FRAMES = 32

PAIR = 2

BOX_PIXELS = 1_638_400

FRAME_PIXELS = 200_704

PRESENT_CRITERIA = {"false": "not visible at this moment", "true": "visible at this moment"}

def clock(seconds: float) -> str:
    """``mm:ss.ss``."""
    minutes = int(seconds // 60)
    return f"{minutes:02d}:{seconds - 60 * minutes:05.2f}"

def windows(n_frames: int, size: int = WINDOW_FRAMES) -> list[tuple[int, int]]:
    """[start, end) frame ranges of the requests of a video (``size`` frames each, the last one shorter)."""
    return [(a, min(n_frames, a + size)) for a in range(0, n_frames, size)]

def pad_pairs(frames: list) -> list:
    """."""
    return frames + frames[-1:] if len(frames) % PAIR else list(frames)

def video_line(first: int, frames: int, fps: float, start: float) -> str:
    return (f"Video: images {first} to {first + frames - 1} are its frames in order, {fps:g} per second, "
            f"from {clock(start)}.")

def video_state(state: Any, first: int, frames: int, fps: float, start: float) -> Any:
    """The state of a request whose images ``first`` .. ``first + frames - 1`` (1-based) are a video's frames: the
    video line, then the request's own state. The same for every request with that video, whatever it asks."""
    line = video_line(first, frames, fps, start)
    if state in (None, "", {}, []):
        return line
    if isinstance(state, dict):
        return {"video" if "video" not in state else "video frames": line, **state}
    return line + "\n\n" + P.describe(state)

def moments(first: int, frames: int, fps: float, start: float) -> list[dict]:
    """The moments of a window: per frame pair, its time (the mean of the pair's times) and its images (1-based)."""
    return [{"t": round(start + (k + (PAIR - 1) / 2) / fps, 4), "images": [first + k + j for j in range(PAIR)]}
            for k in range(0, frames - frames % PAIR, PAIR)]

def moment_text(target: str, moment: dict) -> str:
    images = " and ".join(str(i) for i in moment["images"])
    return f"{target}\nMoment: {clock(moment['t'])} (images {images})."

def box_question(target: str, moment: dict | None = None) -> dict:
    return {"type": "box", "instructions": target if moment is None else moment_text(target, moment)}

def presence_question(target: str, moment: dict) -> dict:
    return {"type": "noul", "criteria": dict(PRESENT_CRITERIA),
            "instructions": f"Is the target visible at this moment?\nTarget: {moment_text(target, moment)}"}

def branches(ext: str, question: dict, gold: Any = None) -> list[dict]:
    """Core-type branches of one box / track item: ``{"question", "kind": "box" | "present", "gold", "moment"}``.

    ``question``: an image box (``{"type": "box", "instructions"}``), a moment box (``"moment": {"t", "images"}``) or a
    track window (``{"type": "track", "instructions", "moments": [...]}``). ``gold``: a box dict (image box), ``{"box",
    "present"}`` (moment), or one such dict per moment (track); None (or a None entry) asks without a target."""
    target = question["instructions"]
    if ext == "box" and question.get("moment") is None:
        return [{"question": box_question(target), "kind": "box", "gold": gold, "moment": None}]
    marks = [question["moment"]] if ext == "box" else list(question["moments"])
    golds = [gold] if ext == "box" else list(gold or [None] * len(marks))
    if len(golds) != len(marks):
        raise ValueError(f"{len(golds)} truths for {len(marks)} moments")
    out = []
    for m, g in zip(marks, golds):
        present = None if g is None else g.get("present")
        box = None if g is None or not present else g.get("box")
        out.append({"question": presence_question(target, m), "kind": "present",
                    "gold": None if present is None else int(bool(present)), "moment": m})
        out.append({"question": box_question(target, m), "kind": "box", "gold": box, "moment": m})
    return out

@dataclass
class BoxRequest:
    rid: str
    state: list[int]
    blocks: list[list[int]]
    counts: list[int]
    ext: list[str | None]
    kinds: list[str | None]
    gold: list[Any]
    extra: list[tuple[int, int, int]]
    media: dict = field(default_factory=dict)
    plan: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

def cap_image(image, max_pixels: int):
    """A PIL image scaled down (aspect kept, Lanczos: the Jev kit's fit) to at most ``max_pixels`` pixels."""
    from PIL import Image

    w, h = image.size
    if w * h <= max_pixels:
        return image
    s = math.sqrt(max_pixels / (w * h))
    return image.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)

def knots_of(knots: dict | None, ext: str) -> list | None:
    return (knots or {}).get(ext)

def decide(r: BoxRequest, probs: dict[int, list[torch.Tensor]], items: Sequence[tuple[str, dict, Any]],
           knots: dict | None = None) -> list[dict]:
    """."""
    per: dict[int, list[dict]] = {}
    pending: dict[tuple[int, float], float] = {}
    for qi, ps in sorted(probs.items()):
        item, moment = r.plan[qi]["item"], r.plan[qi]["moment"]
        if r.kinds[qi] == "present":
            pending[(item, moment["t"])] = float(ps[-1][1])
            continue
        ans = B.answer([p.tolist() for p in ps], knots_of(knots, r.ext[qi]))
        d = {"box": ans["box"], "confidence": ans["confidence"], "confidence_raw": ans["confidence_raw"]}
        if moment is not None:
            d = {"time": moment["t"], **d, "visible": pending.pop((item, moment["t"]), None)}
        per.setdefault(item, []).append(d)
    out = []
    for i, (ext, question, _) in enumerate(items):
        got = per.get(i, [])
        out.append({"track": got} if ext == "track" else (got[0] if got else None))
    return out

# modeling_mobius.py (76755262)
VIDEO_LINE = re.compile(r"Video: images \d+ to \d+ are its frames in order, [0-9.]+ per second, from \d+:\d\d\.\d\d\.")
