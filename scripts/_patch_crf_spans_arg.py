# -*- coding: utf-8 -*-
"""给 evaluate_official_flatten_strategies.py 增加 --crf-spans（默认 fp16 旧文件），
以对比 fp16 CRF / fp32 CRF 两种集成协议。"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "evaluate_official_flatten_strategies.py")
t = open(P, encoding="utf-8").read()

old_head = '''def main():
    texts, gold = load_gold()'''
new_head = '''def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--crf-spans", default="outputs/crf_char/crf_char_pred_spans.json",
                    help="CRF dev span 预测文件（默认 fp16 基线）")
    args = ap.parse_args()
    texts, gold = load_gold()'''
assert old_head in t, "main 头部未匹配"
t = t.replace(old_head, new_head)

old_path = '''    crf = json.load(open(os.path.join(ROOT, "outputs/crf_char/crf_char_pred_spans.json"), encoding="utf-8"))'''
new_path = '''    crf = json.load(open(os.path.join(ROOT, args.crf_spans), encoding="utf-8"))'''
assert old_path in t, "CRF 路径未匹配"
t = t.replace(old_path, new_path)

open(P, "w", encoding="utf-8").write(t)
print("patched")
