# -*- coding: utf-8 -*-
"""临时：基于 6 模型预测缓存分析各 seed 质量与投票阈值"""
import json
import sys
from collections import Counter

sys.path.insert(0, ".")

from src.utils.metrics import NERMetrics

cache = json.load(open("outputs/gp_char/gp_char_pred_cache.json", encoding="utf-8"))
print("缓存模型清单:")
for p in cache["checkpoints"]:
    print("  ", p)
preds = [[[tuple(s) for s in spans] for spans in pm] for pm in cache["preds"]]
samples = json.load(open("data/processed/dev.json", encoding="utf-8"))
n_models = cache["n_models"]


def gold_of(bi):
    return [(s, e, t) for s, e, t in samples[bi]["entities"]]


def eval_single(mi):
    m = NERMetrics()
    for bi, per_model in enumerate(preds):
        m.update(per_model[mi], gold_of(bi))
    return m.get_results()["strict"]


def eval_vote(min_k, type_k=None):
    type_k = type_k or {}
    m = NERMetrics()
    for bi, per_model in enumerate(preds):
        votes = Counter()
        for spans in per_model:
            votes.update(set(spans))
        final = [s for s, c in votes.items() if c >= type_k.get(s[2], min_k)]
        m.update(final, gold_of(bi))
    return m.get_results()["strict"]


print("\n=== 各 seed 单模型 (k=1 即自身预测) ===")
for mi in range(n_models):
    r = eval_single(mi)
    print(f"model{mi+1}: P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f}")

print("\n=== 6 模型投票阈值扫描 ===")
for k in [2, 3, 4, 5]:
    r = eval_vote(k)
    print(f"k={k}: P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f}")

print("\n=== 6 模型 + 逐类型微调 ===")
combos = [
    (4, {}),
    (4, {"address": 3, "scene": 3}),
    (4, {"address": 2, "scene": 2, "position": 3}),
    (3, {"position": 4}),
    (5, {"address": 3, "scene": 3}),
]
for k, tk in combos:
    r = eval_vote(k, tk)
    print(f"k={k} {tk}: P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f}")
