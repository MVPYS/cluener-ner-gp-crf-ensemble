# -*- coding: utf-8 -*-
"""异构成员加权投票（OOF 选 k）：clean 成员权重 1，异构成员权重 w

用法: python scripts/weighted_vote_oof.py --cache <merged cache> --n-clean 4 --hetero-w 2
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]
GRID = [round(x, 2) for x in np.arange(1.0, 6.01, 0.25)]


def tk(t):
    return TYPES.index(t) if t in TYPES else 99


def f1(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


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
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n-clean", type=int, default=4)
    ap.add_argument("--hetero-w", type=float, default=1.0)
    ap.add_argument("--weights", default="", help="逐模型权重，逗号分隔；给定则覆盖 n-clean/hetero-w")
    ap.add_argument("--crf-spans", default="outputs/crf_char/crf_char_pred_spans.json")
    ap.add_argument("--crf-w", type=float, default=1.0)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    texts = [s["text"] for s in dev]
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    n = len(gold)
    cache = json.load(open(os.path.join(ROOT, args.cache), encoding="utf-8"))
    n_models = cache["n_models"]
    c = json.load(open(os.path.join(ROOT, args.crf_spans), encoding="utf-8"))
    crf_sets = [{(int(s[0]), int(s[1]), s[2]) for s in x} for x in c["preds"]]

    if args.weights:
        wlist = [float(x) for x in args.weights.split(",")]
        assert len(wlist) == n_models, f"权重数 {len(wlist)} != 模型数 {n_models}"
    else:
        wlist = [1.0 if m < args.n_clean else args.hetero_w for m in range(n_models)]

    votes_all = []
    for i in range(n):
        v = defaultdict(float)
        for m in range(n_models):
            w = wlist[m]
            for sp in cache["preds"][i][m]:
                v[(int(sp[0]), int(sp[1]), sp[2])] += w
        for sp in crf_sets[i]:
            v[sp] += args.crf_w
        votes_all.append(v)

    def flatten(v, k):
        kept = {sp for sp, c_ in v.items() if c_ >= k}
        out, used = [], set()
        for (a, b, t) in sorted(kept, key=lambda x: (-v[x], -(x[1] - x[0]), x[0], tk(x[2]))):
            if any(y in used for y in range(a, b + 1)):
                continue
            out.append((a, b, t))
            used.update(range(a, b + 1))
        return set(out)

    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    folds = np.zeros(n, int)
    for idx, s in enumerate(perm):
        folds[s] = idx % 5

    oof = [set() for _ in range(n)]
    ks = []
    for f in range(5):
        tune = [s for s in range(n) if folds[s] != f]
        held = [s for s in range(n) if folds[s] == f]
        best = (-1, None)
        for k in GRID:
            tmp = [set() for _ in range(n)]
            for s in tune:
                tmp[s] = flatten(votes_all[s], k)
            m = metrics(tmp, gold, texts, tune)[0]
            if m > best[0]:
                best = (m, k)
        ks.append(best[1])
        for s in held:
            oof[s] = flatten(votes_all[s], best[1])

    micro, macro, smacro = metrics(oof, gold, texts, list(range(n)))
    print(f"{os.path.basename(args.cache)} w={args.weights or args.hetero_w}: "
          f"micro={micro:.4f} macro={macro:.4f} s-macro={smacro:.4f} k={ks}")
    json.dump({"cache": args.cache, "hetero_w": args.hetero_w, "micro": round(micro, 4),
               "macro": round(macro, 4), "string_macro": round(smacro, 4), "k": ks,
               "oof_preds": [[[int(a), int(b), t] for (a, b, t) in sorted(oof[i])] for i in range(n)]},
              open(os.path.join(ROOT, args.output), "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
