"""Call Nano Banana 3 (gemini-nano-banana-3) for instance segmentation.

As of 2026-12, dense perception is only on the v1beta Gemini API, through
the Interactions API, on the paid tier. You send an image plus a prompt
and ask for a lossless PNG; the model paints each instance in a flat
colour. See "Promptable dense visual perception" in the Gemini API image
generation guide.

The request shape below follows the Image understanding guide
(v1beta client, image part + text part, output read from
interaction.output_image.data). Field names in RESPONSE_FORMAT are the
part most likely to change; if a call fails with an unknown-field error,
check the current guide and edit build_request() only.
"""
from __future__ import annotations

import base64
import io
import os
import time
from dataclasses import dataclass

from PIL import Image

MODEL = "gemini-nano-banana-3"

DEFAULT_PROMPT = (
    "Generate an instance segmentation map of every cell nucleus in this "
    "microscopy image. Paint each nucleus as one flat, solid colour that is "
    "unique to that nucleus, and paint everything else pure black. Separate "
    "touching nuclei with different colours. No gradients, outlines, text, "
    "shading or other changes. Keep the map pixel-aligned with the input."
)


@dataclass
class CallResult:
    image: Image.Image
    latency_s: float
    usage: dict


def _client():
    from google import genai  # pip install google-genai

    return genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options={"api_version": "v1beta"},
    )


def _png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def build_request(img: Image.Image, prompt: str, image_size: str, thinking: str) -> dict:
    return dict(
        model=MODEL,
        input=[
            {"type": "image", "data": _png_b64(img), "mime_type": "image/png"},
            {"type": "text", "text": prompt},
        ],
        response_format={
            "type": "image",
            "mime_type": "image/png",  # lossless; JPEG artefacts break colour decoding
            "image_size": image_size,  # "1K" or "2K"
        },
        generation_config={"thinking_level": thinking},  # "high" helps dense scenes
    )


def segment(
    img: Image.Image,
    prompt: str = DEFAULT_PROMPT,
    image_size: str = "1K",
    thinking: str = "high",
    retries: int = 3,
) -> CallResult:
    client = _client()
    req = build_request(img, prompt, image_size, thinking)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            t0 = time.time()
            interaction = client.interactions.create(**req)
            dt = time.time() - t0
            data = base64.b64decode(interaction.output_image.data)
            usage = getattr(interaction, "usage", None)
            usage = usage.model_dump() if hasattr(usage, "model_dump") else (usage or {})
            return CallResult(Image.open(io.BytesIO(data)).convert("RGB"), dt, usage)
        except Exception as e:  # noqa: BLE001 - surface the last error after retries
            last_err = e
            time.sleep(2 ** attempt * 5)
    raise RuntimeError(f"Nano Banana 3 call failed after {retries} tries: {last_err}")


def upscale_for_model(img: Image.Image, target: int) -> Image.Image:
    """Small DSB images (256 px) are upscaled so the long side is `target`.

    The model renders at 1K/2K anyway; feeding a larger input keeps small
    nuclei several output pixels wide. Nearest keeps edges honest.
    """
    w, h = img.size
    s = target / max(w, h)
    if s <= 1:
        return img
    return img.resize((round(w * s), round(h * s)), Image.NEAREST)
