#!/usr/bin/env python
"""Package selected checkpoints into a MultiEnsembleModel artifact.

Usage:
    python scripts/package_multi_ensemble.py \
        --checkpoints outputs/multi_seed/seed_101/best_model.pt \
                       outputs/multi_seed/seed_104/best_model.pt \
                       outputs/multi_seed/seed_104/ema_model.pt \
                       outputs/multi_seed/seed_102/best_model.pt
"""
import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import yaml

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output", type=str, default="outputs/multi_ensemble_model.pt")
    parser.add_argument("--thresholds", type=str, default=None,
                        help='逐类型投票阈值 JSON，例如 {"default":4,"address":3}')
    args = parser.parse_args()

    with open(os.path.join(BASE_DIR, args.config), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_path = os.path.join(BASE_DIR, args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    thresholds = {}
    if args.thresholds:
        thresholds = json.loads(args.thresholds)

    torch.save({
        "config": config,
        "checkpoint_paths": [os.path.abspath(p) for p in args.checkpoints],
        "mode": "majority",
        "thresholds": thresholds,
    }, output_path)
    print("Multi-ensemble artifact saved:", output_path)


if __name__ == "__main__":
    main()
