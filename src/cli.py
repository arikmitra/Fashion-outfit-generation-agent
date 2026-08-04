from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from . import agent


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description=(
            "Generate an original fashion image (fictional model / garment "
            "shot) from a plain-text outfit description."
        )
    )
    parser.add_argument(
        "--outfit",
        required=True,
        help='Plain-text description, e.g. "emerald green silk saree with gold border"',
    )
    parser.add_argument(
        "--out", default="outputs/result.png", help="Where to save the generated image"
    )
    parser.add_argument(
        "--provider", default=None, help="Image generation provider (default: hf-inference)"
    )
    parser.add_argument(
        "--planner",
        default=None,
        choices=["gemini", "claude", "local"],
        help="Prompt-planning backend (default: gemini, free API)",
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=None, help="Seed for reproducible output")
    parser.add_argument(
        "--cache-dir", default=None, help="Cache directory (default: ./.cache)"
    )

    args = parser.parse_args()

    try:
        result = agent.run(
            outfit_request=args.outfit,
            planner_backend=args.planner,
            provider_name=args.provider,
            width=args.width,
            height=args.height,
            seed=args.seed,
            cache_dir=args.cache_dir,
        )
    except Exception as e:
        print(f"Failed: {e}", file=sys.stderr)
        return 1

    result.image.save(args.out)
    print(f"\nSaved: {args.out}")
    print(f"Served from cache: {result.from_cache}")
    if result.spec.notes:
        print(f"Notes: {result.spec.notes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
