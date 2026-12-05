# -*- coding: utf-8 -*-
"""让 soft_fusion_v2.py 保存 OOF 预测（供错误分析/嵌套统计）"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "soft_fusion_v2.py")
t = open(P, encoding="utf-8").read()

old = '''    payload = {
        "protocol": {"tuning": "dev 5-fold OOF", "selection": "platform centre (tol 0.002)",'''
new = '''    oof_dump = [[[int(i), int(j), str(t)] for (i, j, t) in sorted(oof_keys[s])] for s in range(n)]
    payload = {
        "oof_preds": oof_dump,
        "protocol": {"tuning": "dev 5-fold OOF", "selection": "platform centre (tol 0.002)",'''

assert old in t
t = t.replace(old, new)
open(P, "w", encoding="utf-8").write(t)
print("patched")
