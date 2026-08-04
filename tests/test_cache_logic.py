"""
Standalone smoke test: verifies cache hit/miss behavior for the prompt-
planning stage (across all three backends: gemini, claude, local) and the
image-generation stage, using fake clients (no network, no real API keys
needed). Run with: python3 tests/test_cache_logic.py
"""
import os
import shutil
import sys
import tempfile
import types
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from src.cache import DiskCache

FAKE_SPEC_JSON = (
    '{"garment_summary": "green saree", "style_and_mood": "festive", '
    '"generation_prompt": "a fictional fashion model wearing an emerald '
    'saree, studio lighting", "negative_prompt": "blurry, deformed hands", '
    '"notes": ""}'
)


def test_disk_cache_basic():
    tmp = tempfile.mkdtemp()
    try:
        cache = DiskCache(root=tmp)
        payload = {"prompt": "red dress", "model": "x"}
        assert cache.get_image(payload) is None
        img = Image.new("RGB", (8, 8), "red")
        cache.put_image(payload, img)
        got = cache.get_image(payload)
        assert got is not None
        assert got.size == (8, 8)
        assert cache.stats.hits == 1
        assert cache.stats.misses == 1
        print("test_disk_cache_basic: PASS")
    finally:
        shutil.rmtree(tmp)


def test_gemini_planner_caching():
    tmp = tempfile.mkdtemp()
    try:
        from src import prompt_planners

        cache = DiskCache(root=tmp)

        fake_response = types.SimpleNamespace(text=FAKE_SPEC_JSON)
        fake_client = MagicMock()
        fake_client.models.generate_content.return_value = fake_response

        import google.genai as genai_mod

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}), \
             patch.object(genai_mod, "Client", return_value=fake_client):
            spec1 = prompt_planners.build_generation_spec(
                "emerald saree", backend="gemini", cache=cache
            )
            assert fake_client.models.generate_content.call_count == 1
            spec2 = prompt_planners.build_generation_spec(
                "emerald saree", backend="gemini", cache=cache
            )
            # Same request text -> served from cache, no second API call
            assert fake_client.models.generate_content.call_count == 1
            assert spec1.generation_prompt == spec2.generation_prompt

        print("test_gemini_planner_caching: PASS")
    finally:
        shutil.rmtree(tmp)


def test_claude_planner_caching():
    tmp = tempfile.mkdtemp()
    try:
        from src import prompt_planners

        cache = DiskCache(root=tmp)

        fake_response = types.SimpleNamespace(
            content=[types.SimpleNamespace(type="text", text=FAKE_SPEC_JSON)]
        )
        fake_client = MagicMock()
        fake_client.messages.create.return_value = fake_response

        with patch("anthropic.Anthropic", return_value=fake_client), \
             patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fake-key"}):
            spec1 = prompt_planners.build_generation_spec(
                "emerald saree", backend="claude", cache=cache
            )
            assert fake_client.messages.create.call_count == 1
            spec2 = prompt_planners.build_generation_spec(
                "emerald saree", backend="claude", cache=cache
            )
            assert fake_client.messages.create.call_count == 1
            assert spec1.generation_prompt == spec2.generation_prompt

        print("test_claude_planner_caching: PASS")
    finally:
        shutil.rmtree(tmp)


def test_local_planner_caching():
    tmp = tempfile.mkdtemp()
    try:
        from src import prompt_planners

        cache = DiskCache(root=tmp)

        fake_llm = MagicMock()
        fake_llm.create_chat_completion.return_value = {
            "choices": [{"message": {"content": FAKE_SPEC_JSON}}]
        }

        # Reset class-level cached weights so the mock actually gets used
        prompt_planners.LocalPlanner._llm = None

        with patch("llama_cpp.Llama", return_value=fake_llm), \
             patch(
                 "src.prompt_planners._ensure_local_model_downloaded",
                 return_value="/fake/path/model.gguf",
             ):
            spec1 = prompt_planners.build_generation_spec(
                "emerald saree", backend="local", cache=cache
            )
            assert fake_llm.create_chat_completion.call_count == 1
            spec2 = prompt_planners.build_generation_spec(
                "emerald saree", backend="local", cache=cache
            )
            # Cache hit -> no second inference call
            assert fake_llm.create_chat_completion.call_count == 1
            assert spec1.generation_prompt == spec2.generation_prompt

        prompt_planners.LocalPlanner._llm = None
        print("test_local_planner_caching: PASS")
    finally:
        shutil.rmtree(tmp)


def test_backend_cache_isolation():
    """Same request text under different backends should not collide."""
    tmp = tempfile.mkdtemp()
    try:
        from src import prompt_planners

        cache = DiskCache(root=tmp)

        fake_response = types.SimpleNamespace(
            content=[types.SimpleNamespace(type="text", text=FAKE_SPEC_JSON)]
        )
        fake_claude = MagicMock()
        fake_claude.messages.create.return_value = fake_response

        fake_gemini_response = types.SimpleNamespace(
            text=FAKE_SPEC_JSON.replace("festive", "different-backend-marker")
        )
        fake_gemini = MagicMock()
        fake_gemini.models.generate_content.return_value = fake_gemini_response

        import google.genai as genai_mod

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "fake", "GEMINI_API_KEY": "fake"}):
            with patch("anthropic.Anthropic", return_value=fake_claude):
                spec_claude = prompt_planners.build_generation_spec(
                    "same text", backend="claude", cache=cache
                )
            with patch.object(genai_mod, "Client", return_value=fake_gemini):
                spec_gemini = prompt_planners.build_generation_spec(
                    "same text", backend="gemini", cache=cache
                )

        assert fake_claude.messages.create.call_count == 1
        assert fake_gemini.models.generate_content.call_count == 1
        assert spec_claude.style_and_mood != spec_gemini.style_and_mood

        print("test_backend_cache_isolation: PASS")
    finally:
        shutil.rmtree(tmp)


def test_generation_caching():
    tmp = tempfile.mkdtemp()
    try:
        from src.providers import HFInferenceProvider

        cache = DiskCache(root=tmp)
        fake_hf_client = MagicMock()
        fake_hf_client.text_to_image.return_value = Image.new("RGB", (4, 4), "blue")

        with patch(
            "src.providers.os.environ.get",
            side_effect=lambda k, d=None: "fake-token" if k == "HF_TOKEN" else d,
        ):
            with patch("huggingface_hub.InferenceClient", return_value=fake_hf_client):
                provider = HFInferenceProvider(cache=cache)
                img1 = provider.generate("a fictional model in a red dress", "blurry")
                assert fake_hf_client.text_to_image.call_count == 1
                img2 = provider.generate("a fictional model in a red dress", "blurry")
                assert fake_hf_client.text_to_image.call_count == 1
                assert img1.size == img2.size

        print("test_generation_caching: PASS")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    test_disk_cache_basic()
    test_gemini_planner_caching()
    test_claude_planner_caching()
    test_local_planner_caching()
    test_backend_cache_isolation()
    test_generation_caching()
    print("\nAll tests passed.")
