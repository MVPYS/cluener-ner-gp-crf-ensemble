# -*- coding: utf-8 -*-
"""修正 extra-scores 坐标：score_dump_gp 存 token 坐标，需 -1 转字符坐标"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "soft_fusion_v2.py")
t = open(P, encoding="utf-8").read()
old = '''            for s_idx, cands in enumerate(payload["samples"]):
                for (a, b, c, logit) in cands:
                    lookup[s_idx][(int(a), int(b), int(c))] = float(logit)'''
new = '''            for s_idx, cands in enumerate(payload["samples"]):
                for (a, b, c, logit) in cands:
                    # score_dump_gp 存的是 token 坐标（含 CLS 偏移），转为字符坐标
                    lookup[s_idx][(int(a) - 1, int(b) - 1, int(c))] = float(logit)'''
assert old in t, "pattern missing"
open(P, "w", encoding="utf-8").write(t.replace(old, new))
print("patched")
