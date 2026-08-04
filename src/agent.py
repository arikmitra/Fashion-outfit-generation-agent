"""
Orchestrator: chains prompt-planning (pluggable backend: Gemini free API by
default, Claude, or a local <500MB model) -> text-to-image generation (HF
Inference API, free tier), with a shared disk cache so repeated requests
(same outfit text, same generation params) never re-call either API or
re-download anything.

No image input anywhere in this pipeline -- it only ever takes a text
description and produces a new, original fashion image.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from PIL import Image

from . import prompt_planners, providers
from .cache import DiskCache

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("fashion_gen")


@dataclass
class RunResult:
    image: Image.Image
    spec: prompt_planners.GenerationSpec
    from_cache: bool


def run(
    outfit_request: str,
    planner_backend: str | None = None,
    provider_name: str | None = None,
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
    cache_dir: str | None = None,
) -> RunResult:
    cache = DiskCache(root=cache_dir)

    logger.info("Planning generation prompt (backend=%s)...", planner_backend or "gemini (default)")
    spec = prompt_planners.build_generation_spec(
        outfit_request, backend=planner_backend, cache=cache
    )
    logger.info("Generation prompt: %s", spec.generation_prompt)
    if spec.notes:
        logger.info("Notes: %s", spec.notes)

    provider = providers.get_provider(provider_name, cache=cache)

    hits_before = cache.stats.hits
    logger.info("Generating image via %s...", provider.__class__.__name__)
    image = provider.generate(
        prompt=spec.generation_prompt,
        negative_prompt=spec.negative_prompt,
        width=width,
        height=height,
        seed=seed,
    )
    from_cache = cache.stats.hits > hits_before

    logger.info(
        "Cache stats: %d hits / %d total (%.0f%% hit rate)",
        cache.stats.hits,
        cache.stats.total,
        cache.stats.hit_rate * 100,
    )

    return RunResult(image=image, spec=spec, from_cache=from_cache)
