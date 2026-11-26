"""The one place an image task's figure is read off the envelope (image-duplication-v1).

Container players receive ONLY the task envelope (framework/container.py), so the figure travels
inside it: ``input.image_b64`` (base64 of the PNG/JPEG bytes) and ``input.image_mime``. Every
image adapter reads it through :func:`envelope_image`, so the checks below are made once:

* a task with no image RAISES. An image adapter that quietly sent the prompt alone would publish
  a text-only guess as a vision score (no-pretending rule);
* only ``image/png`` and ``image/jpeg`` are accepted, and the bytes must start with that format's
  magic number, so a mislabelled payload cannot reach a provider under the wrong type;
* the decoded size is capped (CONTRACT.md: at most 600 KB per figure; the cap here is 2 MB so a
  slightly larger real figure fails at the generator's own check, not silently here).
"""
from __future__ import annotations

import base64
import binascii
import hashlib

MAX_IMAGE_BYTES = 2 * 1024 * 1024
_MAGIC = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff"}
SUFFIX = {"image/png": ".png", "image/jpeg": ".jpg"}


class MissingImage(RuntimeError):
    """The envelope carries no usable figure; the task must error, never run text-only."""


def envelope_image(envelope: dict) -> tuple[bytes, str]:
    """``(image bytes, mime)`` from ``envelope["input"]``, or :class:`MissingImage`."""
    payload = envelope.get("input") if isinstance(envelope, dict) else None
    if not isinstance(payload, dict) or not payload.get("image_b64"):
        raise MissingImage("image task envelope has no input.image_b64; refusing to send the prompt without the figure")
    mime = str(payload.get("image_mime") or "image/png").lower()
    if mime not in _MAGIC:
        raise MissingImage(f"input.image_mime {mime!r} is not one of {sorted(_MAGIC)}")
    try:
        data = base64.b64decode(payload["image_b64"], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MissingImage(f"input.image_b64 is not valid base64: {exc}") from exc
    if not data.startswith(_MAGIC[mime]):
        raise MissingImage(f"input.image_b64 does not start with the {mime} signature")
    if len(data) > MAX_IMAGE_BYTES:
        raise MissingImage(f"figure is {len(data)} bytes; the cap is {MAX_IMAGE_BYTES}")
    return data, mime


def data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def image_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
