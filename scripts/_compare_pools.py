# -*- coding: utf-8 -*-
"""新旧最佳池的逐类型对比 + 错误互补性分析（CPU）

输入两份 OOF dump：
  base4 = outputs/ensemble/oof_base4_dump.json（clean4+CRF）
  best  = outputs/ensemble/oof_m6_macrecipe_elc.json（clean4+MacBERT-recipe+ELECTRA+CRF）
输出：
  1) 逐类型 TP/FP/FN/F1（两池）
  2) 样本级"修好/引入"统计（同一句上，旧池错→新池对，旧池对→新池错）
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def f1(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9)


def load(rel):
    d = json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))
    return [{(int(a), int(b), c) for a, b, c in s} for s in d["oof_preds"]]


def per_type(preds, gold, ids):
    stats = {t: [0, 0, 0] for t in TYPES}
    for i in ids:
        p, g = preds[i], gold[i]
        for e in p & g:
            stats[e[2]][0] += 1
        for e in p - g:
            stats[e[2]][1] += 1
        for e in g - p:
            stats[e[2]][2] += 1
    return {t: (f1(*v), v) for t, v in stats.items()}


def main():
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    ids = list(range(len(gold)))

    old = load("outputs/ensemble/oof_base4_dump.json")
    new = load("outputs/ensemble/oof_m6_macrecipe_elc.json")

    po, pn = per_type(old, gold, ids), per_type(new, gold, ids)
    print(f"{'类型':<14}{'旧池 F1':>9}{'新池 F1':>9}{'Δ':>8}   旧(TP/FP/FN)      新(TP/FP/FN)")
    for t in TYPES:
        fo, vo = po[t]
        fn_, vn = pn[t]
        print(f"{t:<14}{fo:>9.4f}{fn_:>9.4f}{fn_-fo:>+8.4f}   {vo[0]:>4}/{vo[1]:<4}/{vo[2]:<4}   {vn[0]:>4}/{vn[1]:<4}/{vn[2]:<4}")

    # 样本级修好/引入
    fixed = broke = same_ok = same_bad = 0
    for i in ids:
        eo = len(old[i] - gold[i]) - len(gold[i] - old[i])   # 旧池净错误
        en = len(new[i] - gold[i]) - len(gold[i] - new[i])
        if eo > 0 and en <= 0:
            fixed += 1
        elif eo <= 0 and en > 0:
            broke += 1
        elif eo <= 0 and en <= 0:
            same_ok += 1
        else:
            same_bad += 1
    print(f"\n样本级（净错误数对比）: 新池修好 {fixed} 句 / 新池变差 {broke} 句 / 两者皆净对 {same_ok} / 两者皆净错 {same_bad}")

    j = sum(len(old[i] & new[i]) for i in ids) / max(sum(len(old[i] | new[i]) for i in ids), 1)
    print(f"两池预测集合 Jaccard: {j:.4f}")


if __name__ == "__main__":
    main()
