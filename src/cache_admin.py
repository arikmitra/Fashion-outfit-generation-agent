"""
Small CLI for inspecting and maintaining the disk cache.

    python -m src.cache_admin stats
    python -m src.cache_admin prune --days 30
"""

from __future__ import annotations

import argparse

from .cache import DiskCache


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect/maintain the local cache")
    parser.add_argument("--cache-dir", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stats", help="Show cache size and entry counts")

    prune = sub.add_parser("prune", help="Delete entries older than N days")
    prune.add_argument("--days", type=float, default=30.0)

    args = parser.parse_args()
    cache = DiskCache(root=args.cache_dir)

    if args.command == "stats":
        n_images = len(list(cache.image_dir.glob("*.png")))
        n_json = len(list(cache.json_dir.glob("*.json")))
        size_mb = cache.size_bytes() / (1024 * 1024)
        print(f"Cache root: {cache.root.resolve()}")
        print(f"Cached images: {n_images}")
        print(f"Cached prompt specs: {n_json}")
        print(f"Total size: {size_mb:.2f} MB")
    elif args.command == "prune":
        removed = cache.prune_older_than(args.days * 86400)
        print(f"Removed {removed} entries older than {args.days} days")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
