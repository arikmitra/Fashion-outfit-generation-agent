# Fashion Gen — Text-to-Image Fashion Generation Pipeline

Generates an **original fashion image** — a fictional model, mannequin, or
garment shot — from a plain-text outfit description (e.g. "emerald green
silk saree with gold border", "streetwear look for a rainy day").

This tool takes **text input only**. There is no photo upload, no image
editing, and no fetching of images from URLs anywhere in the pipeline —
every generated image is newly created by the model, not a modification of
an existing photo of a real person.

## How it works

1. **Prompt planning** — turns your plain-text request into a detailed,
   diffusion-friendly prompt (garment details, style, lighting,
   composition) plus a negative prompt. Pluggable backend, no image
   generation or vision involved at this stage — text in, text out:
   - **Gemini (default)** — Google's Gemini API free tier
     (`gemini-2.5-flash`). No credit card required.
   - **Local (`local`)** — a small (<500MB) instruction-tuned model
     (Qwen2.5-0.5B-Instruct, Q4 quantized GGUF, ~400MB) run fully offline
     via `llama.cpp`. No API key, no network call after the one-time
     download. Weaker prompt quality than the hosted options — the
     tradeoff for zero API dependency.
   - **Claude (`claude`)** — Anthropic's API. Paid; useful if you already
     have credits and want stronger prompt planning.
2. **Image generation (Hugging Face Inference API, free tier)** — sends the
   planned prompt to a small, fast, open text-to-image model hosted on
   Hugging Face's free Serverless Inference API. No API cost, no local GPU.
3. **Disk cache** — every stage is cached locally by content hash, so
   repeating the same request (same text, same backend, same generation
   settings) never re-calls an API or re-downloads a model. See
   [Caching](#cache-management) below.

```
 ┌───────────────────────┐     ┌─────────────────────────┐     ┌──────────────┐
 │ Prompt planning         │ --> │ Text-to-image generation │ --> │ Save output   │
 │ (Gemini / local / Claude)│     │ (HF Inference API, free) │     │ + cache write │
 └───────────────────────┘     └─────────────────────────┘     └──────────────┘
             ^                              ^
             |______________ disk cache (skip API call on repeat) ____________|
```

## Why this design

- **Free by default, end to end.** Gemini's free tier handles prompt
  planning (no card required) and Hugging Face's free Serverless Inference
  API handles image generation. Nothing in the default path costs money.
- **A genuinely offline option too.** The `local` backend needs no API key
  and no internet after its one-time ~400MB model download, for cases
  where you don't want any external API in the loop at all.
- **No real-person photo input.** The pipeline has no code path that
  accepts, fetches, or edits a photo of a person, real or otherwise —
  removing an entire class of misuse (non-consensual imagery of real
  people) at the design level, not just via a disclaimer.
- **Caching that actually avoids repeat work.** Every expensive call
  (prompt planning, HF image generation) is keyed by a hash of its exact
  inputs — including which backend produced it — and cached to disk.
  Re-running the same request is instant and free after the first call.
  The local model's weights are also cached on first download via
  `huggingface_hub`'s own cache, so they're never re-downloaded.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt   # or install only the backend(s) you'll use

cp .env.example .env
```

Edit `.env` — at minimum, set `HF_TOKEN` (image generation) and one
prompt-planning backend's credentials:

```
# Image generation (always required)
HF_TOKEN=hf_...                   # huggingface.co/settings/tokens (free, no card needed)

# Prompt planning: pick one
GEMINI_API_KEY=AIza...            # aistudio.google.com/apikey (free, default backend)
# ANTHROPIC_API_KEY=sk-ant-...    # only if using --planner claude
# (local backend needs no key at all)
```

**Never hardcode API keys directly in source files.** All keys/tokens are
read exclusively via `os.environ.get(...)`, populated from `.env` at
startup. If a key doesn't seem to be picked up (common in IDEs like VS
Code, which often launch processes with a different working directory than
your terminal), see [Troubleshooting](#troubleshooting-env-vars-not-loading)
below — the fix is to make `.env` discovery robust, not to hardcode the
key in code.

## Usage

```bash
# Default: Gemini free API for prompt planning
python -m src.cli --outfit "emerald green silk saree with gold border" \
    --out outputs/result.png

# Fully offline prompt planning (after first model download)
python -m src.cli --outfit "minimalist streetwear, earth tones" \
    --planner local --out outputs/result2.png

# Claude for prompt planning
python -m src.cli --outfit "1970s disco jumpsuit" \
    --planner claude --out outputs/result3.png
```

Run it again with the exact same `--outfit` text, `--planner`, and
generation settings and it returns instantly from cache instead of calling
either API.

### Cache management

```bash
python -m src.cache_admin stats            # size, entry counts
python -m src.cache_admin prune --days 30   # delete entries older than 30 days
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--outfit` | *(required)* | Plain-text fashion/outfit description |
| `--out` | `outputs/result.png` | Output file path |
| `--planner` | `gemini` | Prompt-planning backend: `gemini`, `claude`, or `local` |
| `--width` / `--height` | `1024` | Output image dimensions |
| `--seed` | none | Fix for reproducible output |
| `--cache-dir` | `.cache` | Cache directory |
| `--provider` | `hf-inference` | Image generation provider |

## Configuration

| Env var | Purpose |
|---|---|
| `PROMPT_PLANNER` | Default backend if `--planner` isn't passed (`gemini`/`claude`/`local`) |
| `GEMINI_API_KEY` | Google AI Studio key (free, gemini backend) |
| `GEMINI_MODEL` | Override model (default: `gemini-2.5-flash`) |
| `ANTHROPIC_API_KEY` | Claude API key (only for claude backend) |
| `CLAUDE_MODEL` | Override model (default: `claude-sonnet-4-6`) |
| `HF_TOKEN` | Hugging Face token (free, image generation) |
| `HF_TEXT_TO_IMAGE_MODEL` | Override model (default: `stabilityai/sdxl-turbo`) |
| `HF_PROVIDER` | Override HF routing provider (default: `hf-inference`) |
| `FASHION_GEN_CACHE_DIR` | Cache directory (default: `.cache`) |

## Project structure

- `src/prompt_planners.py` — pluggable prompt-planning backends (Gemini,
  Claude, local <500MB model), each cached by (backend, model, request).
- `src/providers.py` — HF Inference API text-to-image client, with retry
  on cold-start, cached by (prompt, negative_prompt, model, size, seed).
- `src/cache.py` — the shared disk cache all stages use.
- `src/cache_admin.py` — CLI to inspect/prune the cache.
- `src/agent.py` — orchestrates planning → generation.
- `src/cli.py` — command-line entry point.
- `tests/test_cache_logic.py` — unit tests for cache hit/miss behavior
  across all three planner backends and the image provider (mocked
  clients, no network access or API keys required).

## Design notes

- **Backend-isolated caching.** Cache keys include the backend name and
  model id, so switching `--planner` never serves a stale result from a
  different backend, and each backend's cache entries coexist cleanly.
- **Local model downloaded once, reused forever.** The `local` backend
  uses `huggingface_hub.hf_hub_download`, which itself caches to
  `~/.cache/huggingface/hub` (or `HF_HOME`) and skips re-downloading a
  file it already has — combined with the class-level model-instance
  cache in `LocalPlanner`, weights are loaded into memory once per process
  and the file is fetched from disk (not network) on every run after the
  first.
- **Retry with backoff on generation** — HF's free serverless models can be
  "cold" on first invocation; the provider retries with backoff instead of
  failing immediately.
- **Deterministic, order-independent cache keys** — cache keys are a hash
  of sorted JSON, so key construction order never causes spurious misses.
- **Separated image/JSON cache namespaces** — avoids naming collisions and
  makes the cache directory easy to inspect (`.cache/images`, `.cache/json`).
- **Robust `.env` discovery.** `prompt_planners.py` loads environment
  variables with `dotenv.load_dotenv(find_dotenv(usecwd=False))`, which
  searches upward from the source file's location rather than only the
  current working directory. This matters because some IDEs (VS Code's
  "Run Python File" in particular) launch the process with its cwd set to
  the file's own folder, not the project root — a plain `load_dotenv()`
  in that setup silently finds nothing and every `os.environ.get(...)`
  call returns `None`, even though `.env` is present and correctly filled
  in at the project root.

## Troubleshooting: env vars not loading

If `os.environ.get("SOME_KEY")` is returning `None` even though it's set in
`.env`, this is essentially always a `.env`-discovery or environment-scope
issue, not a bug in `os.environ.get` itself. Before hardcoding anything,
check:

1. **Working directory mismatch.** `load_dotenv()` with no arguments only
   looks in the current working directory. IDE "run" buttons frequently
   use a different cwd than your terminal. This project already works
   around this (see Design notes above); if you still hit it elsewhere,
   confirm with:
   ```python
   from dotenv import load_dotenv, find_dotenv
   print("found:", find_dotenv())
   print("loaded:", load_dotenv(find_dotenv()))
   ```
   An empty `found:` means no `.env` was located anywhere upward from that
   file — check your IDE's configured working directory.
2. **Debugger/run config has its own environment**, separate from your
   shell — variables `export`ed in a terminal aren't inherited by a
   separate debug/run configuration unless it explicitly loads from that
   shell.
3. **Typos or formatting in `.env`** — stray spaces around `=`
   (`KEY = value`), quotes, or the value being set in `.env.example`
   instead of `.env`.

**Do not hardcode API keys or tokens into source files** as a workaround —
besides being a secrets leak the moment the file is committed or shared,
it silently breaks the ability to swap keys, rotate credentials, or run
the project with someone else's config.
