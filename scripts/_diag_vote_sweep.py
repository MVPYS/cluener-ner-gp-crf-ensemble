# -*- coding: utf-8 -*-
"""临时：在预测缓存上扫描投票阈值组合"""
import json
import sys
from collections import Counter

sys.path.insert(0, ".")

from src.utils.metrics import NERMetrics

preds = json.load(open("outputs/gp_char_pred_cache.json", encoding="utf-8"))
preds = [[[tuple(s) for s in spans] for spans in pm] for pm in preds]
samples = json.load(open("data/processed/dev.json", encoding="utf-8"))


def evaluate(default_k, type_k=None):
    type_k = type_k or {}
    m = NERMetrics()
    for bi, per_model in enumerate(preds):
        votes = Counter()
        for spans in per_model:
            votes.update(set(spans))
        final = [s for s, c in votes.items() if c >= type_k.get(s[2], default_k)]
        gold = [(s, e, t) for s, e, t in samples[bi]["entities"]]
        m.update(final, gold)
    return m.get_results()["strict"]


variants = [
    ("k=2 (baseline)", 2, {}),
    ("k=3", 3, {}),
    ("k=4 (全票)", 4, {}),
    ("k=2, address=3", 2, {"address": 3}),
    ("k=2, address=4", 2, {"address": 4}),
    ("k=2, address=3, scene=3", 2, {"address": 3, "scene": 3}),
    ("k=3, address=2, scene=2", 3, {"address": 2, "scene": 2}),
    ("k=3, address=2, scene=2, position=2", 3, {"address": 2, "scene": 2, "position": 2}),
    ("k=2, game=3", 2, {"game": 3}),
    ("k=2, movie=3", 2, {"movie": 3}),
    ("k=3, address=2", 3, {"address": 2}),
    ("k=3, scene=2", 3, {"scene": 2}),
    ("k=3, position=2", 3, {"position": 2}),
    ("k=3, movie=2", 3, {"movie": 2}),
    ("k=3, game=2", 3, {"game": 2}),
    ("k=3, book=2", 3, {"book": 2}),
    ("k=3, company=2", 3, {"company": 2}),
]
print(f"{'变体':<34s} {'P':>8s} {'R':>8s} {'F1':>8s}")
best = None
for name, k, tk in variants:
    r = evaluate(k, tk)
    print(f"{name:<34s} {r['precision']:>8.4f} {r['recall']:>8.4f} {r['f1']:>8.4f}")
    if best is None or r["f1"] > best[1]["f1"]:
        best = (name, r, k, tk)
print("\n最优:", best[0], best[1], "k=", best[2], best[3])
