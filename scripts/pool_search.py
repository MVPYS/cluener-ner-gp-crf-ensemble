# -*- coding: utf-8 -*-
"""池组合搜索（CPU）：枚举模型池子集 × CRF 权重，全部走 dev 五折 OOF 选 k

用法：
  python scripts/pool_search.py --output outputs/ensemble/pool_search.json
模型池来源：
  clean4   outputs/gp_char/gp_char_pred_cache.json
  w03_4    outputs/gp_char/w03_pred_cache.json
  recipe3  outputs/gp_char/recipe3_pred_cache.json
  macbert  outputs/gp_char/macbert_pred_cache.json
  electra  outputs/gp_char/electra_pred_cache.json（存在时自动加入）
"""
import argparse
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]
POOLS = {
    "clean4": "outputs/gp_char/gp_char_pred_cache.json",
    "w03_4": "outputs/gp_char/w03_pred_cache.json",
    "recipe3": "outputs/gp_char/recipe3_pred_cache.json",
    "macbert": "outputs/gp_char/macbert_pred_cache.json",
    "electra": "outputs/gp_char/electra_pred_cache.json",
}
CRF = "outputs/crf_char/crf_char_pred_spans.json"
GRID = [round(x, 2) for x in np.arange(1.0, 6.01, 0.25)]


def tk(t):
    return TYPES.index(t) if t in TYPES else 99


def f1(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def load_pool(names):
    models = []
    for n in names:
        d = json.load(open(os.path.join(ROOT, POOLS[n]), encoding="utf-8"))
        for m in range(d["n_models"]):
            models.append([[tuple(int(x) if k < 2 else x for k, x in enumerate(sp)) for sp in d["preds"][i][m]]
                           for i in range(len(d["preds"]))])
    return models


def votes_for(models, crf_sets, crf_w, i):
    v = defaultdict(int)
    for m in models:
        for sp in m[i]:
            v[sp] += 1
    if crf_sets is not None and crf_w:
        for sp in crf_sets[i]:
            v[sp] += crf_w
    return v


def flatten(votes, k):
    kept = {sp for sp, c in votes.items() if c >= k}
    out, used = [], set()
    for (a, b, t) in sorted(kept, key=lambda x: (-votes[x], -(x[1] - x[0]), x[0], tk(x[2]))):
        if any(y in used for y in range(a, b + 1)):
            continue
        out.append((a, b, t))
        used.update(range(a, b + 1))
    return set(out)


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


def oof_eval(models, crf_sets, crf_w, gold, texts, n, folds, n_folds):
    votes_all = [votes_for(models, crf_sets, crf_w, i) for i in range(n)]
    oof = [set() for _ in range(n)]
    chosen = []
    for f in range(n_folds):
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
        chosen.append(best[1])
        for s in held:
            oof[s] = flatten(votes_all[s], best[1])
    return metrics(oof, gold, texts, list(range(n))), chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="outputs/ensemble/pool_search.json")
    ap.add_argument("--max-size", type=int, default=3)
    args = ap.parse_args()

    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    texts = [s["text"] for s in dev]
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    n = len(gold)
    c = json.load(open(os.path.join(ROOT, CRF), encoding="utf-8"))
    crf_sets = [{(int(s[0]), int(s[1]), s[2]) for s in x} for x in c["preds"]]

    avail = [k for k, v in POOLS.items() if os.path.exists(os.path.join(ROOT, v))]
    print("可用池:", avail, flush=True)

    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    folds = np.zeros(n, int)
    for idx, s in enumerate(perm):
        folds[s] = idx % 5

    rows = []
    subsets = []
    for size in range(1, args.max_size + 1):
        subsets.extend(itertools.combinations(avail, size))
    print(f"枚举 {len(subsets)} 个子集", flush=True)
    for names in subsets:
        models = load_pool(list(names))
        for w in (0.0, 1.0):
            (micro, macro, smacro), chosen = oof_eval(models, crf_sets if w else None,
                                                      w, gold, texts, n, folds, 5)
            tag = "+".join(names) + (f" +CRF(w={w:g})" if w else "")
            rows.append({"pool": list(names), "crf_w": w, "n_gp": len(models),
                         "micro": round(micro, 4), "macro": round(macro, 4),
                         "string_macro": round(smacro, 4), "k_seq": chosen})
            print(f"{tag:<42} nGP={len(models):2d} micro={micro:.4f} macro={macro:.4f} s-macro={smacro:.4f}",
                  flush=True)

    rows.sort(key=lambda r: -r["string_macro"])
    json.dump(rows, open(os.path.join(ROOT, args.output), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n===== Top 8（按 dev string-macro）=====")
    for r in rows[:8]:
        print(f"{'+'.join(r['pool']):<34} w={r['crf_w']:<4g} nGP={r['n_gp']:2d} "
              f"micro={r['micro']:.4f} macro={r['macro']:.4f} s-macro={r['string_macro']:.4f}")
    print("saved:", args.output)


if __name__ == "__main__":
    main()
