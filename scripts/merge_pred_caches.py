# -*- coding: utf-8 -*-
"""合并多个 GP 预测缓存为一个投票池

用法: python scripts/merge_pred_caches.py --caches a.json b.json --output merged.json
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    loaded = [json.load(open(os.path.join(ROOT, c), encoding="utf-8")) for c in args.caches]
    n_samples = len(loaded[0]["preds"])
    total_models = 0
    merged = [list() for _ in range(n_samples)]
    ckpts = []
    for c in loaded:
        n_models = c["n_models"]
        total_models += n_models
        for i in range(n_samples):
            assert len(c["preds"][i]) == n_models, f"缓存 {c} 样本 {i} 模型数不符"
            merged[i].extend([list(spans) for spans in c["preds"][i]])
        ckpts.extend(c.get("checkpoints", []))

    out = {"n_models": total_models, "with_knowledge": "mixed",
           "checkpoints": ckpts, "preds": merged}
    dst = os.path.join(ROOT, args.output)
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"merged {len(loaded)} caches -> {total_models} models, {n_samples} samples -> {args.output}")


if __name__ == "__main__":
    main()
