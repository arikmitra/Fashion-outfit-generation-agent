"""
Text-to-image generation via Hugging Face's free Serverless Inference API
(Inference Providers router). No image input, no local model weights --
generation happens on HF's hosted infrastructure via `huggingface_hub`.

Free tier notes (see README): rate-limited to a few hundred requests/hour
per token, subject to per-model cold starts, and intended for prototyping
rather than production-volume traffic. That's a good match for this tool,
and the disk cache in `cache.py` means repeated/identical requests never
re-hit the API at all.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod

from PIL import Image

from .cache import DiskCache


class ProviderError(RuntimeError):
    pass


class ImageGenProvider(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
    ) -> Image.Image:
        """Return a newly generated PIL Image for the given prompt."""
        raise NotImplementedError


class HFInferenceProvider(ImageGenProvider):
    """
    Uses Hugging Face's free Inference Providers router for text-to-image.
    Default model is a fast, free-tier-friendly model; override via
    HF_TEXT_TO_IMAGE_MODEL in .env. Default routing provider is "hf-inference"
    (HF's own free serverless backend); override via HF_PROVIDER.

    Requires only an HF_TOKEN (free account, no payment method needed) --
    see https://huggingface.co/settings/tokens
    """

    # Fast, small, free-tier-friendly default. Good quality-for-speed
    # tradeoff on the shared free infrastructure. Swap via env var for a
    # heavier model (e.g. FLUX.1-Krea-dev) if you have PRO / paid credits.
    DEFAULT_MODEL = "black-forest-labs/FLUX.1-schnell"
    DEFAULT_PROVIDER = "auto"

    MAX_RETRIES = 3
    RETRY_BACKOFF_SECONDS = 5  # HF free tier cold-starts models on first call

    def __init__(self, cache: DiskCache | None = None) -> None:
        token = "your token here"
        if not token:
            raise ProviderError(
                "HF_TOKEN not set in environment/.env. Get a free token at "
                "https://huggingface.co/settings/tokens (no payment method required)."
            )
        try:
            from huggingface_hub import InferenceClient
        except ImportError as e:
            raise ProviderError(
                "The 'huggingface_hub' package is required. "
                "Run: pip install huggingface_hub"
            ) from e

        self._model = os.environ.get("HF_TEXT_TO_IMAGE_MODEL", self.DEFAULT_MODEL)
        self._provider_name = os.environ.get("HF_PROVIDER", self.DEFAULT_PROVIDER)
        self._client = InferenceClient(provider=self._provider_name, api_key=token)
        self._cache = cache or DiskCache()

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
    ) -> Image.Image:
        cache_key = {
            "stage": "generation",
            "provider": self._provider_name,
            "model": self._model,
            "prompt": prompt.strip(),
            "negative_prompt": negative_prompt.strip(),
            "width": width,
            "height": height,
            "seed": seed,
        }
        cached = self._cache.get_image(cache_key)
        if cached is not None:
            return cached

        last_error: Exception | None = None
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                kwargs = dict(width=width, height=height)
                if negative_prompt:
                    kwargs["negative_prompt"] = negative_prompt
                if seed is not None:
                    kwargs["seed"] = seed
                image = self._client.text_to_image(
                    prompt,
                    model=self._model,
                    **kwargs,
                )
                self._cache.put_image(cache_key, image)
                return image
            except Exception as e:  # noqa: BLE001 - surfaced via ProviderError
                last_error = e
                # Free-tier models can be "cold" on first call; back off and retry.
                if attempt < self.MAX_RETRIES:
                    time.sleep(self.RETRY_BACKOFF_SECONDS * attempt)
                    continue

        raise ProviderError(
            f"HF Inference generation failed after {self.MAX_RETRIES} attempts: "
            f"{last_error}"
        )


def get_provider(name: str | None = None, cache: DiskCache | None = None) -> ImageGenProvider:
    name = (name or os.environ.get("IMAGE_PROVIDER") or "hf-inference").lower()
    if name in ("hf-inference", "huggingface", "hf"):
        return HFInferenceProvider(cache=cache)
    raise ProviderError(
        f"Unknown provider '{name}'. Add a new ImageGenProvider subclass "
        f"in src/providers.py and register it in get_provider()."
    )
