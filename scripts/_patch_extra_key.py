# -*- coding: utf-8 -*-
"""修正 extra-scores 里 npz 键名：type_idx -> tid"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "soft_fusion_v2.py")
t = open(P, encoding="utf-8").read()
old = 'key = (int(d["start"][k]), int(d["end"][k]), int(d["type_idx"][k]))'
new = 'key = (int(d["start"][k]), int(d["end"][k]), int(d["tid"][k]))'
assert old in t, "pattern missing"
open(P, "w", encoding="utf-8").write(t.replace(old, new))
print("patched")
