# -*- coding: utf-8 -*-
"""修正压平不可复现：排序键补类型次序 tie-breaker（消除 set 迭代序影响）

同时修正 evaluate_official_flat.py 与 evaluate_official_flatten_strategies.py。
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------- strategies 脚本：两处排序键
p1 = os.path.join(BASE, "scripts", "evaluate_official_flatten_strategies.py")
t1 = open(p1, encoding="utf-8").read()

old_len = '''        order = sorted(ps, key=lambda x: (-(x[1] - x[0]), x[0]))'''
new_len = '''        order = sorted(ps, key=lambda x: (-(x[1] - x[0]), x[0],
                                          TYPES.index(x[2]) if x[2] in TYPES else 99))'''
assert old_len in t1, "flatten_by_len key missing"
t1 = t1.replace(old_len, new_len)

old_vote = '''        order = sorted(ps, key=lambda x: (-votes.get(x, 0), -(x[1] - x[0]), x[0]))'''
new_vote = '''        order = sorted(ps, key=lambda x: (-votes.get(x, 0), -(x[1] - x[0]), x[0],
                                          TYPES.index(x[2]) if x[2] in TYPES else 99))'''
assert old_vote in t1, "flatten_by_vote key missing"
t1 = t1.replace(old_vote, new_vote)
open(p1, "w", encoding="utf-8").write(t1)
print("patched strategies")

# ---------- flat_eval 脚本：确认已有 tie-breaker
p2 = os.path.join(BASE, "scripts", "evaluate_official_flat.py")
t2 = open(p2, encoding="utf-8").read()
has_tb = "TYPES.index(x[2])" in t2
print("flat_eval 已有类型 tie-breaker:", has_tb)
