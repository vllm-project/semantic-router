"""Request image decoding shared by Decision 3.0 and vela3-fast-vision.

A request's images are base64 PNG, JPEG or WebP data URLs of at most 16 MiB
(System One's limit) and 16,000,000 pixels (Decision 3.0's released server's
strict loading); PIL decodes each and converts it to RGB, nothing else. Each
family then resizes it with its own processor. An animated PNG or WebP is
refused, as an asset's is: PIL would read its first frame only.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
from typing import Any

from ..assets import animated
from ..errors import MediaError

MAX_IMAGE_BYTES = 16 << 20
MAX_SOURCE_PIXELS = 16_000_000
IMAGE_FORMATS = ("PNG", "JPEG", "WEBP")
DATA_URL_FORMATS = ("png", "jpeg", "jpg", "webp")


def _too_large() -> MediaError:
    return MediaError(
        "image_too_large",
        f"each image must be at most {MAX_IMAGE_BYTES:,} bytes",
        MAX_IMAGE_BYTES,
    )


def _too_many_pixels() -> MediaError:
    return MediaError(
        "image_pixels",
        f"each image must have at most {MAX_SOURCE_PIXELS:,} pixels",
        MAX_SOURCE_PIXELS,
    )


def _payload(value: Any) -> bytes:
    if not isinstance(value, str) or not value.startswith("data:"):
        raise MediaError(
            "image_format", "images must be base64 PNG, JPEG or WebP data URLs"
        )
    header, separator, encoded = value.partition(",")
    kind = header.strip().lower()
    if (
        not separator
        or not kind.startswith("data:image/")
        or not kind.endswith(";base64")
    ):
        raise MediaError(
            "image_format", "a data URL image is data:image/<format>;base64,<data>"
        )
    if kind[len("data:image/") : -len(";base64")] not in DATA_URL_FORMATS:
        raise MediaError(
            "image_format", "images must be base64 PNG, JPEG or WebP data URLs"
        )
    if len(encoded) > 4 * -(-MAX_IMAGE_BYTES // 3):
        raise _too_large()
    try:
        payload = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise MediaError("image_malformed", "invalid base64 image data") from exc
    if len(payload) > MAX_IMAGE_BYTES:
        raise _too_large()
    return payload


def decode(value: Any) -> tuple[Any, str]:
    """An image data URL as an RGB PIL image and the SHA-256 of its encoded bytes; ValueError when invalid."""
    from PIL import Image, UnidentifiedImageError

    payload = _payload(value)
    kind = animated(payload)
    if kind:
        raise MediaError(
            "image_format", f"an animated {kind} is refused; send one frame"
        )
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format not in IMAGE_FORMATS:
                raise MediaError("image_format", "images must be PNG, JPEG or WebP")
            if image.width * image.height > MAX_SOURCE_PIXELS:
                raise _too_many_pixels()
            image.verify()
        with Image.open(io.BytesIO(payload)) as image:
            return image.convert("RGB"), hashlib.sha256(payload).hexdigest()
    except Image.DecompressionBombError as exc:
        # PIL refuses to open an image over its own pixel limit, which is above this one.
        raise _too_many_pixels() from exc
    except (OSError, SyntaxError, UnidentifiedImageError) as exc:
        raise MediaError(
            "image_malformed", f"invalid image data ({type(exc).__name__})"
        ) from exc
