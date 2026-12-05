# -*- coding: utf-8 -*-
"""临时：汇总 GP 知识增强评估结果"""
import json
import os

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
p = os.path.join(BASE, "gp_char", "gp_knowledge_seed42_result.json")
d = json.load(open(p, encoding="utf-8"))
st = d["strict"]
print(f"GP+知识 seed42: P={st['precision']:.4f} R={st['recall']:.4f} F1={st['f1']:.4f}")
print("逐类型 F1:")
for t, v in d["per_type"].items():
    print(f"  {t:<13s} {v['f1']:.4f}")
