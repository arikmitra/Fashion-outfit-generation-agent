"""
Local disk cache for the pipeline.

Two things are worth caching here, for different reasons:

1. Generated images (from the HF text-to-image call). Image generation is
   the slowest and most rate-limited step, and identical prompts (same
   outfit request + same generation params) should never be re-generated.
2. Claude's prompt-planning output (analysis stage). Re-running the exact
   same outfit request through Claude just to get the same JSON spec back
   wastes an API call for no benefit.

Cache key = a stable hash of everything that affects the output (prompt
text, model id, and generation parameters). Values are stored as files on
disk under a cache root, with a small JSON index for metadata/inspection.
Nothing here assumes a particular deployment; it's just a directory you can
point at a persistent volume in production or a temp dir in tests.

This is intentionally a plain filesystem cache (no external service) so the
whole pipeline stays runnable with zero extra infrastructure and zero cost.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

DEFAULT_CACHE_DIR = os.environ.get("FASHION_GEN_CACHE_DIR", ".cache")


def _stable_key(payload: dict[str, Any]) -> str:
    """Deterministic hash of a JSON-serializable payload, order-independent."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0


class DiskCache:
    """
    Generic get/put cache split into two sub-namespaces (images, json) so
    binary and text payloads don't collide and can be inspected separately.
    """

    def __init__(self, root: str | os.PathLike | None = None) -> None:
        self.root = Path(root or DEFAULT_CACHE_DIR)
        self.image_dir = self.root / "images"
        self.json_dir = self.root / "json"
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.json_dir.mkdir(parents=True, exist_ok=True)
        self.stats = CacheStats()

    # ---- images -----------------------------------------------------
    def get_image(self, key_payload: dict[str, Any]) -> Image.Image | None:
        key = _stable_key(key_payload)
        path = self.image_dir / f"{key}.png"
        if path.exists():
            self.stats.hits += 1
            img = Image.open(path)
            img.load()
            return img.convert("RGB")
        self.stats.misses += 1
        return None

    def put_image(self, key_payload: dict[str, Any], image: Image.Image) -> Path:
        key = _stable_key(key_payload)
        path = self.image_dir / f"{key}.png"
        image.save(path, format="PNG")
        meta_path = self.image_dir / f"{key}.meta.json"
        meta_path.write_text(
            json.dumps(
                {"key_payload": key_payload, "cached_at": time.time()}, indent=2
            )
        )
        return path

    # ---- json/text (e.g. Claude's generation spec) -------------------
    def get_json(self, key_payload: dict[str, Any]) -> dict[str, Any] | None:
        key = _stable_key(key_payload)
        path = self.json_dir / f"{key}.json"
        if path.exists():
            self.stats.hits += 1
            return json.loads(path.read_text())
        self.stats.misses += 1
        return None

    def put_json(self, key_payload: dict[str, Any], value: dict[str, Any]) -> Path:
        key = _stable_key(key_payload)
        path = self.json_dir / f"{key}.json"
        path.write_text(json.dumps(value, indent=2))
        return path

    # ---- housekeeping --------------------------------------------------
    def size_bytes(self) -> int:
        total = 0
        for d in (self.image_dir, self.json_dir):
            for f in d.glob("*"):
                total += f.stat().st_size
        return total

    def prune_older_than(self, seconds: float) -> int:
        """Delete cache entries older than `seconds`. Returns count removed."""
        cutoff = time.time() - seconds
        removed = 0
        for f in list(self.image_dir.glob("*")) + list(self.json_dir.glob("*")):
            if f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
                removed += 1
        return removed
