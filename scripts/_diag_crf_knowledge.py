# -*- coding: utf-8 -*-
"""临时：打印 CRF+知识 v4 评估结果"""
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(BASE, "outputs/crf_char/crf_knowledge_v4_result.json")
d = json.load(open(p, encoding="utf-8"))
st = d["strict"]
print("CRF+知识 v4 正式评估: P=%.4f R=%.4f F1=%.4f" % (st["precision"], st["recall"], st["f1"]))
print("逐类型: " + " | ".join("%s:%.3f" % (t, v["f1"]) for t, v in d["per_type"].items()))
