"""
Pluggable prompt-planning backends. Each backend turns a plain-text outfit
request into the same structured GenerationSpec; the rest of the pipeline
doesn't care which one produced it.

Backends:
  - "gemini" (default): Google's Gemini API free tier (gemini-2.5-flash-lite).
    No credit card required. See https://ai.google.dev/gemini-api/docs
  - "claude": Anthropic's Claude API (paid).
  - "local":  A small (<500MB) instruction-tuned model run fully offline via
    llama.cpp. Weights are downloaded once via huggingface_hub's own cache
    (~/.cache/huggingface) and reused on every subsequent run -- see
    `_ensure_local_model_downloaded` below. Quality is noticeably weaker
    than the hosted options (0.5B parameters vs. frontier-scale), which is
    the tradeoff for running with no network call and no API key at all.

Select via PROMPT_PLANNER env var or the `backend` argument to
build_generation_spec(). Every backend shares the same disk cache keyed by
(backend, model, request text), so switching backends doesn't invalidate
previously-cached results for other backends.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from google import genai

from .cache import DiskCache

from dotenv import load_dotenv
load_dotenv()

SYSTEM_PROMPT = """You are a prompt engineer for a text-to-image fashion \
generation pipeline. You will be given a plain-text, possibly vague, \
description of a desired fashion look (garment, occasion, mood, colors, \
etc). You do not generate images -- you produce a precise JSON spec that a \
downstream text-to-image diffusion model will use as its prompt.

The image being generated always depicts an original, fictional fashion \
model or garment-focused shot (e.g. flat-lay, mannequin, studio model shot) \
-- never a real, named, or identifiable person. If the request names a real \
person or asks to depict a specific real individual, ignore that part and \
plan around a generic/fictional model instead.

Respond with ONLY a JSON object (no markdown fences, no preamble) with these keys:
- garment_summary: brief summary of the outfit/garments described
- style_and_mood: aesthetic, mood, or occasion implied by the request
- generation_prompt: a single detailed prompt for a text-to-image diffusion
  model, describing a fictional fashion model or garment shot wearing/
  displaying the described outfit -- include garment details, fabric,
  color palette, pose/framing, lighting, and background/setting
- negative_prompt: things to avoid (e.g. "blurry, extra limbs, deformed
  hands, text, watermark, low quality")
- notes: any ambiguity worth flagging (e.g. request was very vague, or
  named a real person and was redirected to a fictional model)
"""

# Simpler prompt for the small local model -- 0.5B models follow short,
# concrete instructions far more reliably than long multi-part ones.
LOCAL_SYSTEM_PROMPT = """You turn a short fashion request into a JSON prompt \
for an image generator. The image always shows a fictional model, never a \
real person. Output ONLY JSON with keys: garment_summary, style_and_mood, \
generation_prompt, negative_prompt, notes. Keep every value short."""

DEFAULT_NEGATIVE_PROMPT = "blurry, extra limbs, deformed hands, watermark, text, low quality"


@dataclass
class GenerationSpec:
    garment_summary: str
    style_and_mood: str
    generation_prompt: str
    negative_prompt: str
    notes: str


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.endswith("json"):
            text = text[:-4]
    # Some small models wrap the object in extra prose despite instructions;
    # fall back to grabbing the first {...} block.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


def _spec_from_parsed(parsed: dict, fallback_prompt: str) -> dict:
    return {
        "garment_summary": parsed.get("garment_summary", ""),
        "style_and_mood": parsed.get("style_and_mood", ""),
        "generation_prompt": parsed.get("generation_prompt", fallback_prompt),
        "negative_prompt": parsed.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT),
        "notes": parsed.get("notes", ""),
    }


class PromptPlanner(ABC):
    name: str
    model_id: str

    @abstractmethod
    def plan(self, outfit_request: str) -> dict:
        """Return a raw spec dict (see _spec_from_parsed keys)."""
        raise NotImplementedError


# ---------------------------------------------------------------------
# Gemini (free tier, default)
# ---------------------------------------------------------------------
class GeminiPlanner(PromptPlanner):
    name = "gemini"

    def __init__(self) -> None:
        self.model_id = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
        api_key = "you key here"
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not set in environment/.env. Get a free key "
                "(no credit card required) at https://aistudio.google.com/apikey"
            )
        try:
            from google import genai
        except ImportError as e:
            raise RuntimeError(
                "The 'google-genai' package is required. Run: pip install google-genai"
            ) from e

        # Force plain Gemini Developer API mode explicitly. Without this,
        # the SDK will silently switch to Vertex AI / OAuth-credential mode
        # if GOOGLE_GENAI_USE_VERTEXAI (or _ENTERPRISE) happens to be set in
        # the environment -- e.g. leftover from a gcloud/Vertex AI setup --
        # which causes a confusing 401 UNAUTHENTICATED even with a valid key.
        self._client = genai.Client(api_key=api_key, vertexai=False)

    def plan(self, outfit_request: str) -> dict:
        from google.genai import types as genai_types

        try:
            response = self._client.models.generate_content(
                model=self.model_id,
                contents=f"Fashion request: {outfit_request}",
                config=genai_types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    max_output_tokens=700,
                    response_mime_type="application/json",
                ),
            )
        except Exception as e:
            if "UNAUTHENTICATED" in str(e) or "401" in str(e):
                raise RuntimeError(
                    "Gemini rejected the request as unauthenticated. This "
                    "usually means GEMINI_API_KEY is missing/invalid, OR the "
                    "SDK switched into Vertex AI/OAuth mode because "
                    "GOOGLE_GENAI_USE_VERTEXAI or GOOGLE_GENAI_USE_ENTERPRISE "
                    "is set in your environment. Unset those variables, or "
                    "get a fresh free key at https://aistudio.google.com/apikey"
                ) from e
            raise
        text = response.text
        try:
            parsed = _extract_json(text)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Gemini did not return valid JSON: {e}\nRaw: {text[:500]}")
        return _spec_from_parsed(parsed, outfit_request)


# ---------------------------------------------------------------------
# Claude (paid, alternative)
# ---------------------------------------------------------------------
class ClaudePlanner(PromptPlanner):
    name = "claude"

    def __init__(self) -> None:
        self.model_id = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6")
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set in environment/.env")
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)

    def plan(self, outfit_request: str) -> dict:
        response = self._client.messages.create(
            model=self.model_id,
            max_tokens=700,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"Fashion request: {outfit_request}"}],
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        try:
            parsed = _extract_json(text)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Claude did not return valid JSON: {e}\nRaw: {text[:500]}")
        return _spec_from_parsed(parsed, outfit_request)


# ---------------------------------------------------------------------
# Local model (<500MB, fully offline after first download)
# ---------------------------------------------------------------------
LOCAL_MODEL_REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
LOCAL_MODEL_FILE = "qwen2.5-0.5b-instruct-q4_k_m.gguf"  # ~400MB, under the 500MB cap


def _ensure_local_model_downloaded() -> str:
    """
    Download the local GGUF model once via huggingface_hub's own on-disk
    cache (~/.cache/huggingface/hub by default, overridable with HF_HOME).
    huggingface_hub already skips re-downloading a file it has cached, so
    every call after the first returns instantly with no network request.
    """
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=LOCAL_MODEL_REPO, filename=LOCAL_MODEL_FILE)


class LocalPlanner(PromptPlanner):
    """
    Runs a small (<500MB) instruction-tuned model fully offline via
    llama.cpp. No API key, no network call after the one-time model
    download. Prompt-planning quality is noticeably weaker than the hosted
    backends (0.5B parameters) -- expect shorter, less nuanced generation
    prompts. Good for offline use or zero-API-key demos.
    """

    name = "local"
    model_id = LOCAL_MODEL_FILE

    _llm = None  # class-level: load weights once, reuse across instances/calls

    def __init__(self) -> None:
        try:
            from llama_cpp import Llama
        except ImportError as e:
            raise RuntimeError(
                "The 'llama-cpp-python' package is required for the local "
                "backend. Run: pip install llama-cpp-python"
            ) from e

        if LocalPlanner._llm is None:
            model_path = _ensure_local_model_downloaded()
            LocalPlanner._llm = Llama(
                model_path=model_path,
                n_ctx=2048,
                n_threads=os.cpu_count() or 4,
                verbose=False,
            )
        self._llm = LocalPlanner._llm

    def plan(self, outfit_request: str) -> dict:
        result = self._llm.create_chat_completion(
            messages=[
                {"role": "system", "content": LOCAL_SYSTEM_PROMPT},
                {"role": "user", "content": f"Fashion request: {outfit_request}"},
            ],
            max_tokens=400,
            temperature=0.7,
        )
        text = result["choices"][0]["message"]["content"]
        try:
            parsed = _extract_json(text)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Local model did not return valid JSON: {e}\nRaw: {text[:500]}"
            )
        return _spec_from_parsed(parsed, outfit_request)


_PLANNERS: dict[str, type[PromptPlanner]] = {
    "gemini": GeminiPlanner,
    "claude": ClaudePlanner,
    "local": LocalPlanner,
}


def get_planner(name: str | None = None) -> PromptPlanner:
    name = (name or os.environ.get("PROMPT_PLANNER") or "gemini").lower()
    cls = _PLANNERS.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown prompt planner '{name}'. Choose from: {sorted(_PLANNERS)}"
        )
    return cls()


def build_generation_spec(
    outfit_request: str,
    backend: str | None = None,
    cache: DiskCache | None = None,
) -> GenerationSpec:
    """
    Plan a generation spec for `outfit_request` using the selected backend
    (default: Gemini free tier). Cached on (backend, model, request text),
    so identical requests never re-hit the API/model, and switching
    backends doesn't clobber another backend's cached results.
    """
    cache = cache or DiskCache()
    planner = get_planner(backend)

    cache_key = {
        "stage": "analysis",
        "backend": planner.name,
        "model": planner.model_id,
        "prompt_version": 1,
        "outfit_request": outfit_request.strip().lower(),
    }

    cached = cache.get_json(cache_key)
    if cached is not None:
        return GenerationSpec(**cached)

    spec_dict = planner.plan(outfit_request)
    cache.put_json(cache_key, spec_dict)
    return GenerationSpec(**spec_dict)