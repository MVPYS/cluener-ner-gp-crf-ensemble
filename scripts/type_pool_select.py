# -*- coding: utf-8 -*-
"""按类型选池（type-level pool selection），OOF 协议

输入：多个池的 OOF 预测 dump（oof_vote_k.py 生成，含 oof_preds）
每折、每类型：在其余四折上按该类型 F1 选池，该折用选中的池取该类型的预测。
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def f1(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def type_stats(preds, gold, ids, t):
    tp = fp = fn = 0
    for i in ids:
        p = {e for e in preds[i] if e[2] == t}
        g = {e for e in gold[i] if e[2] == t}
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    return tp, fp, fn


def metrics(preds, gold, texts, ids):
    tp = fp = fn = 0
    per = {t: [0, 0, 0] for t in TYPES}
    per_s = {t: [0, 0, 0] for t in TYPES}
    for i in ids:
        p, g = preds[i], gold[i]
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
        for e in p & g:
            per[e[2]][0] += 1
        for e in p - g:
            per[e[2]][1] += 1
        for e in g - p:
            per[e[2]][2] += 1
        text = texts[i]
        ps = {(text[a:b + 1], t) for (a, b, t) in p}
        gs = {(text[a:b + 1], t) for (a, b, t) in g}
        for e in ps & gs:
            per_s[e[1]][0] += 1
        for e in ps - gs:
            per_s[e[1]][1] += 1
        for e in gs - ps:
            per_s[e[1]][2] += 1
    return (f1(tp, fp, fn)[0], sum(f1(*per[t])[0] for t in TYPES) / 10,
            sum(f1(*per_s[t])[0] for t in TYPES) / 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True, help="name=path 形式")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    texts = [s["text"] for s in dev]
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    n = len(gold)

    pools = {}
    for spec in args.pools:
        name, rel = spec.split("=", 1)
        d = json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))
        pools[name] = [{(int(a), int(b), c) for a, b, c in s} for s in d["oof_preds"]]

    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    folds = np.zeros(n, int)
    for idx, s in enumerate(perm):
        folds[s] = idx % 5

    oof = [set() for _ in range(n)]
    picks = {}
    for f in range(5):
        tune = [s for s in range(n) if folds[s] != f]
        held = [s for s in range(n) if folds[s] == f]
        picks[f] = {}
        for t in TYPES:
            best = (-1, None)
            for name, preds in pools.items():
                st = type_stats(preds, gold, tune, t)
                score = f1(*st)[0]
                if score > best[0]:
                    best = (score, name)
            picks[f][t] = best[1]
            for s in held:
                oof[s] |= {e for e in pools[best[1]][s] if e[2] == t}

    micro, macro, smacro = metrics(oof, gold, texts, list(range(n)))
    print(f"按类型选池 OOF: micro={micro:.4f} macro={macro:.4f} string-macro={smacro:.4f}")
    counts = Counter(p for d in picks.values() for p in d.values())
    print("各折选池次数:", dict(counts))
    for f in range(5):
        print(f"  fold {f}:", picks[f])
    json.dump({"oof_micro": round(micro, 4), "oof_macro": round(macro, 4),
               "oof_string_macro": round(smacro, 4),
               "picks": {str(k): v for k, v in picks.items()}},
              open(os.path.join(ROOT, args.output), "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
