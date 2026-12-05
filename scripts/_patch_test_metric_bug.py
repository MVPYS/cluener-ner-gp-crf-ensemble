# -*- coding: utf-8 -*-
"""修复三处：
1) strategies 脚本 test 口径取值错误：official() 返回 (micro, macro)，应取 macro
2) 单字符候选被 int(b) > int(a) 丢弃（本数据零影响，换数据集是隐患）→ 改为 >=
3) 输出中显式标注字段单位（micro / macro）
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------- 1) strategies 取值
p1 = os.path.join(BASE, "scripts", "evaluate_official_flatten_strategies.py")
t1 = open(p1, encoding="utf-8").read()

old1 = '''            test_macro, _ = official(flat, gold, texts, test_mode=True)'''
new1 = '''            # official() 返回 (micro, macro)；test 口径论文报宏平均
            _, test_macro = official(flat, gold, texts, test_mode=True)'''
assert old1 in t1, "test 取值行未找到"
t1 = t1.replace(old1, new1)
open(p1, "w", encoding="utf-8").write(t1)
print("patched 1: strategies test 口径取 macro")

# ---------- 2) 单字符候选过滤
p2 = os.path.join(BASE, "scripts", "evaluate_official_ablation.py")
t2 = open(p2, encoding="utf-8").read()
old2 = '''                 if float(lg) >= threshold and int(b) > int(a)]'''
new2 = '''                 if float(lg) >= threshold and int(b) >= int(a)]'''
assert old2 in t2, "单字符过滤行未找到"
t2 = t2.replace(old2, new2)
open(p2, "w", encoding="utf-8").write(t2)
print("patched 2: 允许单字符候选（>=）")
