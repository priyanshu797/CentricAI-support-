"""
app/image_generation.py
───────────────────────
Cloudflare Workers AI image generation service for CentrixSupport.

Model: @cf/black-forest-labs/flux-2-klein-4b

Public API
──────────
generate_image(prompt, width, height, session_name) → ImageResult
detect_image_intent(text, conv_history)             → ImageIntentResult
build_image_prompt(user_request, context)           → str

The Cloudflare API key is kept strictly on the backend.
Never expose CLOUDFLARE_API_TOKEN in any frontend response.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

import requests

logger = logging.getLogger(__name__)

# ── Config (read from environment) ────────────────────────────────────────────
# Non-secret settings are read once at import time — safe to cache.
# Secret credentials are re-read at call time (via _get_credentials) so they
# are always picked up after load_dotenv() runs in main.py, even if this
# module was imported earlier.
IMAGE_MODEL: str = os.getenv(
    "IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b"
)
IMAGE_GENERATION_ENABLED: bool = (
    os.getenv("IMAGE_GENERATION_ENABLED", "true").lower() not in ("false", "0", "no")
)
IMAGE_REQUEST_TIMEOUT: int = int(os.getenv("IMAGE_REQUEST_TIMEOUT", "60"))
IMAGE_MAX_PROMPT_LEN: int = 1500
IMAGE_DEFAULT_WIDTH: int = 1024
IMAGE_DEFAULT_HEIGHT: int = 1024

# Keep these as module-level names for backwards compat (tests patch them)
CLOUDFLARE_ACCOUNT_ID: str = os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
CLOUDFLARE_API_TOKEN: str = os.getenv("CLOUDFLARE_API_TOKEN", "")


def _get_credentials() -> tuple[str, str]:
    """Return (account_id, api_token) — always read live from environment.

    Re-reading at call time means the values are picked up correctly even
    when load_dotenv() runs after this module is first imported.
    """
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "") or CLOUDFLARE_ACCOUNT_ID
    api_token  = os.getenv("CLOUDFLARE_API_TOKEN",  "") or CLOUDFLARE_API_TOKEN
    return account_id, api_token

# ── Cloudflare API endpoint ────────────────────────────────────────────────────
# Official endpoint: POST /accounts/{account_id}/ai/run/{model}
_CF_API_BASE = "https://api.cloudflare.com/client/v4"


# ── Result types ──────────────────────────────────────────────────────────────
@dataclass
class ImageResult:
    success: bool
    image_bytes: bytes | None = None
    model: str = IMAGE_MODEL
    prompt_used: str = ""
    width: int = IMAGE_DEFAULT_WIDTH
    height: int = IMAGE_DEFAULT_HEIGHT
    latency_ms: float = 0.0
    error: str = ""
    error_code: str = ""   # "no_credentials" | "api_error" | "rate_limit" |
                           # "timeout" | "invalid_response" | "disabled"


@dataclass
class ImageIntentResult:
    is_image_request: bool
    confidence: float          # 0.0–1.0
    cleaned_prompt: str = ""   # the subject/description to generate
    needs_context: bool = False  # True when user refers to previous response


# ── Intent detection ──────────────────────────────────────────────────────────
# Explicit trigger phrases — high confidence
_EXPLICIT_TRIGGERS = re.compile(
    r"\b("
    # Action verbs + image nouns (allow up to 4 words between verb and noun)
    r"(?:generate|create|make|design|produce)"
    r"\s+(?:\w+\s+){0,4}?"
    r"(?:image|picture|illustration|visual|infographic|poster|artwork|photo|sketch|painting|diagram)"
    # draw / paint work standalone — "draw a person", "paint a scene"
    r"|(?:draw|paint)\b"
    r")\b",
    re.IGNORECASE,
)

# Contextual trigger phrases — medium confidence (references prior answer)
_CONTEXTUAL_TRIGGERS = re.compile(
    r"("
    r"\bshow\s+(?:me\s+)?(?:this|that|it)\s+visually\b"
    r"|\bmake\s+(?:a\s+)?(?:picture|visual|image)\s+(?:of|for|about|explaining)\b"
    # "turn X into an infographic/image/visual/poster" — allow up to 8 tokens for X
    r"|\bturn\s+(?:[\w-]+\s+){0,8}into\s+(?:a\s+|an\s+)?(?:image|infographic|visual|poster|picture|illustration)\b"
    r"|\bvisuali[sz]e\s+(?:this|that)\b"
    r"|\bcreate\s+(?:a\s+)?visual\s+(?:version|representation)\b"
    r"|\bcan\s+you\s+(?:show|draw|illustrate)\b"
    r")",
    re.IGNORECASE,
)

# Hard exclusions — never image requests even if trigger words appear
_NOT_IMAGE = re.compile(
    r"\b("
    r"what is|why is|how does|explain|describe|tell me|help me|can you help"
    r"|what are|how can|why do|why am|i feel|i am feeling|feeling"
    r"|what should|should i|is it normal|how to manage"
    r")\b",
    re.IGNORECASE,
)


def detect_image_intent(
    text: str,
    conv_history: list[dict] | None = None,
) -> ImageIntentResult:
    """
    Detect whether a user message is requesting image generation.

    Decision logic (no LLM call — purely heuristic):
    1. Hard-exclude known question/explanation patterns.
    2. Match explicit image trigger phrases → high confidence.
    3. Match contextual trigger phrases → medium confidence (needs context).
    4. Otherwise → not an image request.

    Does NOT use the LLM for detection to avoid unnecessary API calls.
    """
    t = text.strip()

    # Hard exclude — these are always text answers
    if _NOT_IMAGE.search(t) and not _EXPLICIT_TRIGGERS.search(t):
        return ImageIntentResult(is_image_request=False, confidence=0.0)

    # Explicit image request
    if _EXPLICIT_TRIGGERS.search(t):
        # Extract the subject after the trigger phrase
        cleaned = _EXPLICIT_TRIGGERS.sub("", t).strip().strip(".,!?")
        # Remove filler phrases
        cleaned = re.sub(
            r"^(of |for |about |showing |depicting |that shows )", "", cleaned, flags=re.IGNORECASE
        ).strip()
        if not cleaned:
            cleaned = t  # fallback: use the whole text
        return ImageIntentResult(
            is_image_request=True,
            confidence=0.95,
            cleaned_prompt=cleaned,
            needs_context=False,
        )

    # Contextual image request (references previous turn)
    if _CONTEXTUAL_TRIGGERS.search(t):
        return ImageIntentResult(
            is_image_request=True,
            confidence=0.80,
            cleaned_prompt=t,
            needs_context=True,
        )

    return ImageIntentResult(is_image_request=False, confidence=0.0)


# ── Prompt builder ────────────────────────────────────────────────────────────
# Maps wellness keywords to scene descriptors for richer prompts
_WELLNESS_DESCRIPTORS: dict[str, str] = {
    "anxiety":    "serene coastal scene with gentle waves and soft golden light",
    "stress":     "peaceful forest path with dappled sunlight and lush greenery",
    "meditation": "person meditating on a hilltop at sunrise, calm atmosphere",
    "sleep":      "cosy bedroom with soft moonlight and warm ambient glow",
    "breathing":  "open meadow with wildflowers, clear sky, fresh air feel",
    "calm":       "quiet lake reflecting snow-capped mountains at dawn",
    "sadness":    "gentle rain on a window with warm indoor light and a hot drink",
    "anger":      "cool blue ocean waves under a cloudy sky, serene and vast",
    "happiness":  "sunny park with colourful flowers and people enjoying the day",
    "wellness":   "bright, airy wellness studio with plants and natural light",
    "mindfulness":"person sitting peacefully in a Japanese zen garden",
    "self-care":  "luxurious bath with candles, plants, and calming essentials",
    "exercise":   "person doing yoga on a wooden deck overlooking mountains",
    "therapy":    "comfortable, plant-filled therapy room with warm lighting",
    "journaling": "open notebook on a wooden desk with morning coffee and sunlight",
}

_STYLE_SUFFIX = (
    "High-quality digital art, soft and harmonious colour palette, "
    "clean composition, warm natural lighting, calming and uplifting mood, "
    "no text overlays, no watermarks."
)

_INFOGRAPHIC_SUFFIX = (
    "Clean educational infographic style, clear visual hierarchy, "
    "numbered steps, readable sans-serif typography, "
    "calm pastel colour palette, white background, professional design."
)


def build_image_prompt(
    user_request: str,
    context: str = "",
) -> str:
    """
    Convert a short user request into a detailed, model-ready image prompt.

    Rules:
    - Preserve the user's intended subject
    - Enrich with descriptive scene language
    - Never add medical claims
    - Avoid excessive text inside the image
    - Keep under IMAGE_MAX_PROMPT_LEN characters
    """
    request_lower = user_request.lower()

    # Infographic / educational content
    is_infographic = any(
        kw in request_lower
        for kw in ("infographic", "diagram", "chart", "steps", "how-to", "guide", "poster")
    )

    # Find matching wellness descriptor
    base_scene = ""
    for kw, descriptor in _WELLNESS_DESCRIPTORS.items():
        if kw in request_lower:
            base_scene = descriptor
            break

    # Build the prompt
    if is_infographic:
        if context:
            prompt = (
                f"Create a clean educational infographic about: {user_request}. "
                f"Key information to include: {context[:400]}. "
                + _INFOGRAPHIC_SUFFIX
            )
        else:
            prompt = (
                f"Create a clean educational infographic about: {user_request}. "
                + _INFOGRAPHIC_SUFFIX
            )
    elif base_scene:
        prompt = (
            f"Create an illustration of: {base_scene}. "
            f"Theme: {user_request}. "
            + _STYLE_SUFFIX
        )
    else:
        prompt = f"Create a beautiful, peaceful illustration of: {user_request}. " + _STYLE_SUFFIX

    if context and not is_infographic:
        prompt += f" Context: {context[:300]}."

    # Truncate safely
    if len(prompt) > IMAGE_MAX_PROMPT_LEN:
        prompt = prompt[:IMAGE_MAX_PROMPT_LEN]

    return prompt.strip()


# ── Cloudflare API client ─────────────────────────────────────────────────────
def generate_image(
    prompt: str,
    width: int = IMAGE_DEFAULT_WIDTH,
    height: int = IMAGE_DEFAULT_HEIGHT,
    session_name: str = "",
) -> ImageResult:
    """
    Call the Cloudflare Workers AI API to generate an image.

    Returns ImageResult with image_bytes on success, or error details on failure.
    Never raises — all errors are returned in ImageResult.error.
    """
    t0 = time.perf_counter()

    # ── Pre-flight checks ──────────────────────────────────────────────────────
    if not IMAGE_GENERATION_ENABLED:
        return ImageResult(
            success=False,
            error="Image generation is disabled (IMAGE_GENERATION_ENABLED=false).",
            error_code="disabled",
            latency_ms=0.0,
        )

    account_id, api_token = _get_credentials()
    if not account_id or not api_token:
        logger.warning("image_generation: Cloudflare credentials not configured")
        return ImageResult(
            success=False,
            error=(
                "Image generation is not configured. "
                "Please ask the administrator to set CLOUDFLARE_ACCOUNT_ID "
                "and CLOUDFLARE_API_TOKEN."
            ),
            error_code="no_credentials",
            latency_ms=0.0,
        )

    # Sanitise prompt
    prompt = prompt.strip()
    if not prompt:
        return ImageResult(
            success=False,
            error="Empty prompt — cannot generate an image.",
            error_code="invalid_prompt",
            latency_ms=0.0,
        )
    if len(prompt) > IMAGE_MAX_PROMPT_LEN:
        prompt = prompt[:IMAGE_MAX_PROMPT_LEN]

    # Clamp dimensions to Cloudflare-supported values (multiples of 64, 256–2048)
    width = max(256, min(2048, (width // 64) * 64))
    height = max(256, min(2048, (height // 64) * 64))

    url = f"{_CF_API_BASE}/accounts/{account_id}/ai/run/{IMAGE_MODEL}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        # No Content-Type header — requests sets it automatically for multipart
    }
    # FLUX.2 klein requires multipart/form-data, not JSON.
    # Send prompt (and optional dimensions) as form fields.
    form_data: list[tuple[str, str]] = [("prompt", prompt)]
    # Width/height are optional for this model — only send if non-default
    if width != IMAGE_DEFAULT_WIDTH:
        form_data.append(("width", str(width)))
    if height != IMAGE_DEFAULT_HEIGHT:
        form_data.append(("height", str(height)))

    logger.info(
        "image_generation: calling Cloudflare model=%s width=%d height=%d session=%s",
        IMAGE_MODEL, width, height, session_name or "anonymous",
    )

    try:
        resp = requests.post(
            url,
            headers=headers,
            data=form_data,
            timeout=IMAGE_REQUEST_TIMEOUT,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        # ── Rate limit ────────────────────────────────────────────────────────
        if resp.status_code == 429:
            logger.warning("image_generation: rate limited by Cloudflare")
            return ImageResult(
                success=False,
                error=(
                    "Image generation is temporarily unavailable due to rate limiting. "
                    "Please try again in a few minutes."
                ),
                error_code="rate_limit",
                latency_ms=latency_ms,
            )

        # ── Auth error ────────────────────────────────────────────────────────
        if resp.status_code in (401, 403):
            logger.error("image_generation: auth error %d", resp.status_code)
            return ImageResult(
                success=False,
                error="Image generation authentication failed. Please check your Cloudflare API token.",
                error_code="api_error",
                latency_ms=latency_ms,
            )

        # ── Free allowance exhausted / quota ─────────────────────────────────
        if resp.status_code == 402:
            return ImageResult(
                success=False,
                error=(
                    "Image generation free allowance has been exhausted. "
                    "Please check your Cloudflare Workers AI billing."
                ),
                error_code="quota_exhausted",
                latency_ms=latency_ms,
            )

        # ── Other non-200 ─────────────────────────────────────────────────────
        if resp.status_code != 200:
            try:
                err_body = resp.json()
                err_msg = (
                    err_body.get("errors", [{}])[0].get("message", "")
                    or err_body.get("error", "")
                    or f"HTTP {resp.status_code}"
                )
            except Exception:  # noqa: BLE001
                err_msg = f"HTTP {resp.status_code}"
            logger.error("image_generation: API error %d — %s", resp.status_code, err_msg)
            return ImageResult(
                success=False,
                error=f"Image generation failed: {err_msg}",
                error_code="api_error",
                latency_ms=latency_ms,
            )

        # ── Successful response — may be raw binary or JSON wrapper ───────────
        content_type = resp.headers.get("Content-Type", "")
        image_bytes: bytes | None = None

        if "image/" in content_type:
            # Raw binary image response
            image_bytes = resp.content
        else:
            # Try JSON wrapper (some CF models wrap the image in base64)
            try:
                data = resp.json()
                import base64
                # Cloudflare may return {"result": {"image": "<base64>"}}
                b64 = (
                    data.get("result", {}).get("image")
                    or data.get("image")
                )
                if b64:
                    image_bytes = base64.b64decode(b64)
                else:
                    # Fallback: treat the whole body as raw bytes
                    image_bytes = resp.content
            except Exception:  # noqa: BLE001
                image_bytes = resp.content

        # ── Validate it's a real image ─────────────────────────────────────────
        if not image_bytes or len(image_bytes) < 100:
            return ImageResult(
                success=False,
                error="Cloudflare returned an empty or invalid image. Please try again.",
                error_code="invalid_response",
                latency_ms=latency_ms,
            )

        # Quick magic-byte check: PNG (89 50 4E 47) or JPEG (FF D8 FF)
        is_png = image_bytes[:4] == b"\x89PNG"
        is_jpeg = image_bytes[:3] == b"\xff\xd8\xff"
        is_webp = image_bytes[8:12] == b"WEBP" if len(image_bytes) >= 12 else False

        if not (is_png or is_jpeg or is_webp):
            logger.warning(
                "image_generation: unexpected content type, first bytes: %s",
                image_bytes[:16].hex(),
            )
            # Don't reject — some models return different formats; still try to serve it

        logger.info(
            "image_generation: success  size=%d bytes  latency=%.0f ms",
            len(image_bytes), latency_ms,
        )

        return ImageResult(
            success=True,
            image_bytes=image_bytes,
            model=IMAGE_MODEL,
            prompt_used=prompt,
            width=width,
            height=height,
            latency_ms=latency_ms,
        )

    except requests.exceptions.Timeout:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.warning("image_generation: request timed out after %ds", IMAGE_REQUEST_TIMEOUT)
        return ImageResult(
            success=False,
            error=(
                f"Image generation timed out after {IMAGE_REQUEST_TIMEOUT} seconds. "
                "Please try again or simplify your prompt."
            ),
            error_code="timeout",
            latency_ms=latency_ms,
        )
    except requests.exceptions.ConnectionError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.warning("image_generation: connection error — %s", exc)
        return ImageResult(
            success=False,
            error="Unable to reach the image generation service. Please check your internet connection.",
            error_code="network_error",
            latency_ms=latency_ms,
        )
    except Exception as exc:  # noqa: BLE001
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.error("image_generation: unexpected error — %s", exc)
        return ImageResult(
            success=False,
            error="An unexpected error occurred during image generation. Please try again.",
            error_code="unexpected_error",
            latency_ms=latency_ms,
        )
