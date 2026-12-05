# -*- coding: utf-8 -*-
"""临时：汇总重建结果"""
import json
import os

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
rows = []
for s in [42, 43, 44, 45]:
    p = os.path.join(BASE, "gp_char", f"seed{s}", "result.json")
    if os.path.exists(p):
        st = json.load(open(p, encoding="utf-8"))["strict"]
        rows.append((f"GP seed{s}", st))
for name, rel in [("GP 4seed k=2", "gp_char/gp_char_ensemble4.json"),
                  ("CRF 干净", "crf_char/crf_char_result.json")]:
    p = os.path.join(BASE, rel)
    if os.path.exists(p):
        rows.append((name, json.load(open(p, encoding="utf-8"))["strict"]))
print(f"{'模型':<16s} {'P':>8s} {'R':>8s} {'F1':>8s}")
for name, st in rows:
    print(f"{name:<16s} {st['precision']:>8.4f} {st['recall']:>8.4f} {st['f1']:>8.4f}")
