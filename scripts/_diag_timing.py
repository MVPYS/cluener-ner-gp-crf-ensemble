# -*- coding: utf-8 -*-
"""定位 _diag_nested_errors.py 的耗时点"""
import json
import time
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

t0 = time.time()
dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
print("load dev", round(time.time() - t0, 2), "n =", len(dev))

sizes = [len(s.get("entities", [])) for s in dev]
print("gold per sample: max", max(sizes), "avg", sum(sizes) / len(sizes), "first sample entities:", dev[0]["entities"])

t1 = time.time()
pd = json.load(open(os.path.join(ROOT, "outputs/ensemble/soft_fusion_clean4_base.json"), encoding="utf-8"))
print("load pred", round(time.time() - t1, 2), "n_oof", len(pd.get("oof_preds", [])))
sizes_p = [len(x) for x in pd.get("oof_preds", [])]
print("pred per sample: max", max(sizes_p), "avg", sum(sizes_p) / len(sizes_p))

gold = [[(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3] for s in dev]
t2 = time.time()
tot = cont = 0
for ents in gold:
    ents = sorted(set(ents))
    m = len(ents)
    for i in range(m):
        s, e, _ = ents[i]
        tot += 1
        d = 0
        for j in range(m):
            if i == j:
                continue
            s2, e2, _ = ents[j]
            if s2 <= s and e2 >= e and (e2 - s2) > (e - s):
                d += 1
        cont += 1 if d else 0
print("nested scan", round(time.time() - t2, 2), "total", tot, "contained", cont)
