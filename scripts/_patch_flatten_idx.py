# -*- coding: utf-8 -*-
"""修正 test 模式下的类型索引（字符串口径为 (str, type)，span 口径为 (start,end,type)）"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "evaluate_official_flatten_strategies.py")
t = open(P, encoding="utf-8").read()

old = '''        for e in pstr & gstr:
            per[e[2]][0] += 1
        for e in pstr - gstr:
            per[e[2]][1] += 1
        for e in gstr - pstr:
            per[e[2]][2] += 1'''
new = '''        ti = 1 if test_mode else 2
        for e in pstr & gstr:
            per[e[ti]][0] += 1
        for e in pstr - gstr:
            per[e[ti]][1] += 1
        for e in gstr - pstr:
            per[e[ti]][2] += 1'''
assert old in t, "pattern missing"
open(P, "w", encoding="utf-8").write(t.replace(old, new))
print("patched")
