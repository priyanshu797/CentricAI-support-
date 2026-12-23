"""
app/image_service.py
────────────────────
Storage and serving layer for generated images.

Responsibilities:
- Save image bytes to disk with a unique filename
- Validate image files before saving
- Serve images safely through Flask
- Clean up old images (optional, configurable TTL)
- Never store binary data in MongoDB (only file path + metadata)

Storage location: <project_root>/generated_images/
Filenames:        <session_hash>_<uuid4_8chars>_<timestamp>.png
Max file size:    10 MB
Max stored count: 500 per session (oldest deleted first)
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Storage config ─────────────────────────────────────────────────────────────
_BASE_DIR = Path(__file__).resolve().parent.parent
IMAGE_STORAGE_DIR: Path = _BASE_DIR / "generated_images"
MAX_IMAGE_SIZE_BYTES: int = 10 * 1024 * 1024   # 10 MB
MAX_IMAGES_PER_SESSION: int = 50
ALLOWED_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg", ".webp"}
IMAGE_TTL_SECONDS: int = int(os.getenv("IMAGE_TTL_SECONDS", str(7 * 24 * 3600)))  # 7 days


@dataclass
class StoredImage:
    filename: str           # just the filename, e.g. abc123_uuid_1700000000.png
    filepath: str           # absolute path
    url_path: str           # e.g. /generated_images/abc123_uuid_1700000000.png
    size_bytes: int
    created_at: float       # unix timestamp


def _ensure_storage_dir() -> None:
    IMAGE_STORAGE_DIR.mkdir(parents=True, exist_ok=True)


def _session_prefix(session_name: str) -> str:
    """Short, non-reversible prefix to namespace files per session."""
    return hashlib.md5(session_name.encode()).hexdigest()[:8]


def _detect_extension(image_bytes: bytes) -> str:
    """Detect file extension from magic bytes."""
    if image_bytes[:4] == b"\x89PNG":
        return ".png"
    if image_bytes[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if len(image_bytes) >= 12 and image_bytes[8:12] == b"WEBP":
        return ".webp"
    return ".png"  # default: PNG


def save_image(
    image_bytes: bytes,
    session_name: str = "anonymous",
) -> StoredImage | None:
    """
    Validate and save image bytes to disk.
    Returns StoredImage on success, None on failure.
    """
    _ensure_storage_dir()

    # Size check
    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        logger.warning(
            "image_service: image too large (%d bytes > %d limit)",
            len(image_bytes), MAX_IMAGE_SIZE_BYTES,
        )
        return None

    if len(image_bytes) < 100:
        logger.warning("image_service: image too small, likely invalid")
        return None

    # Build a unique filename
    ext = _detect_extension(image_bytes)
    uid = uuid.uuid4().hex[:8]
    prefix = _session_prefix(session_name)
    ts = int(time.time())
    filename = f"{prefix}_{uid}_{ts}{ext}"
    filepath = IMAGE_STORAGE_DIR / filename

    try:
        filepath.write_bytes(image_bytes)
    except OSError as exc:
        logger.error("image_service: failed to write image — %s", exc)
        return None

    logger.info("image_service: saved %s (%d bytes)", filename, len(image_bytes))

    # Prune old images for this session if limit exceeded
    _prune_old_images(prefix)

    return StoredImage(
        filename=filename,
        filepath=str(filepath),
        url_path=f"/generated_images/{filename}",
        size_bytes=len(image_bytes),
        created_at=float(ts),
    )


def _prune_old_images(prefix: str) -> None:
    """Remove oldest images for this session prefix if over the per-session limit."""
    try:
        session_files = sorted(
            [f for f in IMAGE_STORAGE_DIR.glob(f"{prefix}_*") if f.is_file()],
            key=lambda f: f.stat().st_mtime,
        )
        to_delete = session_files[:-MAX_IMAGES_PER_SESSION]
        for f in to_delete:
            try:
                f.unlink()
                logger.debug("image_service: pruned old image %s", f.name)
            except OSError:
                pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("image_service: prune error — %s", exc)


def get_image_path(filename: str) -> Path | None:
    """
    Safely resolve a filename to an absolute path inside IMAGE_STORAGE_DIR.
    Returns None if the file doesn't exist or if path traversal is attempted.
    """
    _ensure_storage_dir()
    # Prevent path traversal: strip directory components
    safe_name = Path(filename).name
    if safe_name != filename:
        logger.warning("image_service: path traversal attempt blocked: %r", filename)
        return None

    # Validate extension
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        logger.warning("image_service: blocked disallowed extension %r", ext)
        return None

    full_path = IMAGE_STORAGE_DIR / safe_name
    if not full_path.exists():
        return None

    return full_path


def cleanup_expired_images() -> int:
    """
    Remove images older than IMAGE_TTL_SECONDS.
    Returns the number of files deleted.
    Call this at startup or on a schedule.
    """
    _ensure_storage_dir()
    cutoff = time.time() - IMAGE_TTL_SECONDS
    deleted = 0
    try:
        for f in IMAGE_STORAGE_DIR.glob("*"):
            if f.is_file() and f.stat().st_mtime < cutoff:
                try:
                    f.unlink()
                    deleted += 1
                except OSError:
                    pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("image_service: cleanup error — %s", exc)
    if deleted:
        logger.info("image_service: cleaned up %d expired images", deleted)
    return deleted
