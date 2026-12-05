# -*- coding: utf-8 -*-
"""嵌套消融：删除严格被其他预测包含的 span，看 F1 变化（CPU 秒级）

对照两组：
  A. 原样（含嵌套预测）
  B. 去掉"严格嵌套在其他预测内部"的 span
同时统计：被删的 span 里有多少是真阳性（TP）
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def f1(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def main():
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    for name in ("soft_fusion_all10_recipe.json", "soft_fusion_v2.json"):
        path = os.path.join(ROOT, "outputs/ensemble", name)
        if not os.path.exists(path):
            continue
        d = json.load(open(path, encoding="utf-8"))
        pred = [{(int(a), int(b), c) for a, b, c in s} for s in d["oof_preds"]]

        tp = fp = fn = 0
        removed = removed_tp = 0
        flat_pred = []
        for s in range(len(gold)):
            ps = pred[s]
            # 严格被其他预测包含的 span 视为嵌套预测
            nested = set()
            for (a, b, t) in ps:
                for (a2, b2, t2) in ps:
                    if (a2, b2, t2) == (a, b, t):
                        continue
                    if a2 <= a and b2 >= b and (b2 - a2) > (b - a):
                        nested.add((a, b, t))
                        break
            kept = ps - nested
            flat_pred.append(kept)
            removed += len(nested)
            removed_tp += len(nested & gold[s])

        def score(plist):
            tp = fp = fn = 0
            for s in range(len(gold)):
                tp += len(plist[s] & gold[s])
                fp += len(plist[s] - gold[s])
                fn += len(gold[s] - plist[s])
            return f1(tp, fp, fn)

        a = score(pred)
        b = score(flat_pred)
        print(f"== {name} ==")
        print(f"  A 原样:        F1={a[0]:.4f} P={a[1]:.4f} R={a[2]:.4f}")
        print(f"  B 删嵌套预测:  F1={b[0]:.4f} P={b[1]:.4f} R={b[2]:.4f}  (Δ={b[0]-a[0]:+.4f})")
        print(f"  删除 {removed} 条，其中 TP {removed_tp} 条 → 净 FP 减少 {removed - removed_tp}")


if __name__ == "__main__":
    main()
