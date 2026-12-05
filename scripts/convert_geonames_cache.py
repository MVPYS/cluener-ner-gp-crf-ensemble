#!/usr/bin/env python
"""Convert GeoNames JSON cache to a lighter binary .pt cache.

Usage:
    python scripts/convert_geonames_cache.py
"""
import argparse
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=str, default="data/processed/geonames_cache.json")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    from src.knowledge.geonames_client import GeoNamesKnowledge

    if args.output is None:
        args.output = args.cache[:-5] + ".pt" if args.cache.endswith(".json") else args.cache + ".pt"

    geo = GeoNamesKnowledge.build_from_geonames(
        data_dir="data/geonames",
        knowledge_dim=128,
        cache_path=args.cache,
    )
    geo.save_cache_binary(args.output)
    print(f"Converted: {os.path.abspath(args.cache)} -> {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
