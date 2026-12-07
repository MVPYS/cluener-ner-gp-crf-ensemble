# -*- coding: utf-8 -*-
"""从 OOF 预测 JSON 计算 dev 三口径：micro / macro / string-macro

用法: python scripts/_eval_oof_string_macro.py --oof outputs/ensemble/soft_fusion_all10_recipe.json
"""
import argparse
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
    return 2 * p * r / max(p + r, 1e-9), p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", required=True)
    args = ap.parse_args()

    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    texts = [s["text"] for s in dev]
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    d = json.load(open(os.path.join(ROOT, args.oof), encoding="utf-8"))
    preds = [[(int(a), int(b), c) for a, b, c in s] for s in d["oof_preds"]]

    tp = fp = fn = 0
    for p, g in zip(preds, gold):
        ps = set(p)
        tp += len(ps & g)
        fp += len(ps - g)
        fn += len(g - ps)
    micro = f1(tp, fp, fn)

    per = {t: [0, 0, 0] for t in TYPES}
    for ps, g in zip(preds, gold):
        ps = set(ps)
        for e in ps & g:
            per[e[2]][0] += 1
        for e in ps - g:
            per[e[2]][1] += 1
        for e in g - ps:
            per[e[2]][2] += 1
    macro = sum(f1(*per[t])[0] for t in TYPES) / 10

    per_s = {t: [0, 0, 0] for t in TYPES}
    for i, (ps, g) in enumerate(zip(preds, gold)):
        text = texts[i]
        pstr = {(text[a:b + 1], t) for (a, b, t) in ps}
        gstr = {(text[a:b + 1], t) for (a, b, t) in g}
        for e in pstr & gstr:
            per_s[e[1]][0] += 1
        for e in pstr - gstr:
            per_s[e[1]][1] += 1
        for e in gstr - pstr:
            per_s[e[1]][2] += 1
    smacro = sum(f1(*per_s[t])[0] for t in TYPES) / 10

    print(f"{os.path.basename(args.oof)}")
    print(f"  dev micro       = {micro[0]:.4f}  (P {micro[1]:.4f} / R {micro[2]:.4f}, TP {tp} FP {fp} FN {fn})")
    print(f"  dev macro       = {macro:.4f}")
    print(f"  dev string-macro= {smacro:.4f}")


if __name__ == "__main__":
    main()
