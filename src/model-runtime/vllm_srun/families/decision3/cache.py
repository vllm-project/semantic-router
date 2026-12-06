"""Content-addressed caches of a Decision 3.0 model: processed media on the host, vision features on its device.

Both hold values computed exactly as a miss computes them, so a hit changes no answer: a processed image or video
is a function of its encoded bytes and the package's processor settings, and the vision tower's features are a
function of the pixel rows it reads, including how many copies of a request's images one tower call holds.
"""

from __future__ import annotations

import hashlib
from typing import Any

# Host bytes of processed images and videos (FP32 patch rows) one model keeps.
MEDIA_CACHE_BYTES = 4 << 30
# Device bytes of vision-tower features one model keeps.
FEATURE_CACHE_BYTES = 2 << 30


def url_digest(value: Any) -> str | None:
    """SHA-256 of a media data URL's text (None for anything else), the key of its processed form."""
    if not isinstance(value, str):
        return None
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()
