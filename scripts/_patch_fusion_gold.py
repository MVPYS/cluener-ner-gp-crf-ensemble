# -*- coding: utf-8 -*-
"""修正 soft_fusion_v2：评估 gold 必须用完整 dev gold（3072），不能用候选表 gold 标记（3060）

原因：候选表 gold 标记只覆盖"进入候选并集的 gold 实体"，recall 分母缺 12 条，
会把 F1 系统性高估（实测 +0.0016）。
"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "soft_fusion_v2.py")
t = open(P, encoding="utf-8").read()

old = '''    gold_sets = []
    for s in range(n):
        rows = np.nonzero(samples[s]["gold"])[0]
        gold_sets.append({(int(samples[s]["start"][r]), int(samples[s]["end"][r]),
                           TYPE_NAMES[int(samples[s]["tid"][r])]) for r in rows})'''
new = '''    # 评估用完整 dev gold（不能用候选表 gold 标记：那只覆盖候选并集内的 gold）
    import json as _json
    _dev = _json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    gold_sets = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3}
                 for s in _dev]
    assert len(gold_sets) == n'''
assert old in t, "gold_sets 构造段未匹配"
open(P, "w", encoding="utf-8").write(t.replace(old, new))
print("patched")
