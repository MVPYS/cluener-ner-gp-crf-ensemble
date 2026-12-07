# -*- coding: utf-8 -*-
"""修正 make_submission_ensemble.py 的 import 路径"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "make_submission_ensemble.py")
t = open(P, encoding="utf-8").read()
old = "from src.evaluate_crf_three_metrics import tags_to_spans"
new = 'sys.path.insert(0, os.path.join(ROOT, "scripts"))\nfrom evaluate_crf_three_metrics import tags_to_spans'
assert old in t, "import 行未找到"
open(P, "w", encoding="utf-8").write(t.replace(old, new))
print("patched")
