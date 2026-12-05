#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""打包 GlobalPointer 多 seed 集成为自包含 artifact（含全部权重）

用法:
  python scripts\\package_gp_ensemble.py --config config\\config_large_globalpointer.yaml ^
         --checkpoints outputs\\gp_char_seed42\\best_model.pt outputs\\gp_char_seed43\\best_model.pt ^
         outputs\\gp_char_seed44\\best_model.pt outputs\\gp_char_seed45\\best_model.pt ^
         --output outputs\\gp_ensemble_model_char.pt ^
         --thresholds "{\\"default\\":2}"
"""
import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config_large_globalpointer.yaml")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output", type=str, default="outputs/gp_char/gp_ensemble_model_char.pt")
    parser.add_argument("--thresholds", type=str, default=None,
                        help='逐类型最少票数 JSON，如 {"default":3,"address":2}')
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    thresholds = {}
    if args.thresholds:
        # 兼容 shell 引号被吞的情况：单引号 JSON 也接受
        raw = args.thresholds.replace("'", '"')
        thresholds = json.loads(raw)

    state_dicts = []
    meta = []
    for p in args.checkpoints:
        ck = torch.load(p, map_location="cpu")
        state_dicts.append(ck["model_state_dict"])
        meta.append({"path": os.path.abspath(p), "step": ck.get("step", -1), "best_f1": ck.get("best_f1", 0.0)})
        print(f"已加载: {p} (step={ck.get('step', -1)}, best_f1={ck.get('best_f1', 0.0):.4f})")

    artifact = {
        "model_type": "globalpointer",
        "config": config,
        "state_dicts": state_dicts,
        "thresholds": thresholds,
        "n_models": len(state_dicts),
        "sources": meta,
    }
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save(artifact, args.output)
    print(f"\nGP 集成 artifact 已保存: {args.output} (模型数={len(state_dicts)}, 阈值={thresholds})")


if __name__ == "__main__":
    main()
