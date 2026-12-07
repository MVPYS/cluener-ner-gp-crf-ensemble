# -*- coding: utf-8 -*-
"""硬投票集成的 OOF 选 k + bootstrap CI

协议：dev 五折；每折 k 只在其余四折上选（网格 2.0~5.0 step 0.25），该折用选出的 k 生成预测；
拼接 OOF 后计算 micro / macro / string-macro，并做 1000 次 bootstrap 95% CI。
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


def tk(t):
    return TYPES.index(t) if t in TYPES else 99


def f1(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def build_votes(cache, crf_sets, crf_w, i):
    votes = defaultdict(int)
    for m in range(cache["n_models"]):
        for sp in cache["preds"][i][m]:
            votes[(int(sp[0]), int(sp[1]), sp[2])] += 1
    if crf_sets is not None and crf_w:
        for sp in crf_sets[i]:
            votes[sp] += crf_w
    return votes


def flatten(votes, k):
    kept = {sp for sp, c in votes.items() if c >= k}
    out, used = [], set()
    for (a, b, t) in sorted(kept, key=lambda x: (-votes[x], -(x[1] - x[0]), x[0], tk(x[2]))):
        if any(x in used for x in range(a, b + 1)):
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
    micro = f1(tp, fp, fn)[0]
    macro = sum(f1(*per[t])[0] for t in TYPES) / 10
    smacro = sum(f1(*per_s[t])[0] for t in TYPES) / 10
    return micro, macro, smacro


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gp-cache", required=True)
    ap.add_argument("--crf-spans", default="")
    ap.add_argument("--crf-w", type=float, default=1.0)
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--fold-seed", type=int, default=42)
    args = ap.parse_args()

    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    texts = [s["text"] for s in dev]
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    n = len(gold)
    cache = json.load(open(os.path.join(ROOT, args.gp_cache), encoding="utf-8"))
    crf_sets = None
    if args.crf_spans:
        c = json.load(open(os.path.join(ROOT, args.crf_spans), encoding="utf-8"))
        crf_sets = [{(int(s[0]), int(s[1]), s[2]) for s in x} for x in c["preds"]]

    votes_all = [build_votes(cache, crf_sets, args.crf_w, i) for i in range(n)]

    rng = np.random.RandomState(args.fold_seed)
    perm = rng.permutation(n)
    folds = np.zeros(n, int)
    for idx, s in enumerate(perm):
        folds[s] = idx % args.n_folds

    grid = [round(x, 2) for x in np.arange(2.0, 5.01, 0.25)]
    oof = [set() for _ in range(n)]
    chosen = {}
    for f in range(args.n_folds):
        tune = [s for s in range(n) if folds[s] != f]
        held = [s for s in range(n) if folds[s] == f]
        best = (-1, None)
        for k in grid:
            preds = {s: flatten(votes_all[s], k) for s in tune}
            tmp = [set() for _ in range(n)]
            for s in tune:
                tmp[s] = preds[s]
            m = metrics(tmp, gold, texts, tune)[0]
            if m > best[0]:
                best = (m, k)
        chosen[f] = {"k": best[1], "tune_micro": round(best[0], 4)}
        for s in held:
            oof[s] = flatten(votes_all[s], best[1])
        print(f"fold {f}: k={best[1]} tune={best[0]:.4f}", flush=True)

    micro, macro, smacro = metrics(oof, gold, texts, list(range(n)))
    # bootstrap
    rng2 = np.random.RandomState(0)
    vals = []
    for _ in range(args.n_boot):
        sub = rng2.choice(n, n, replace=True).tolist()
        vals.append(metrics(oof, gold, texts, sub)[0])
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    print(f"\nOOF: micro={micro:.4f} macro={macro:.4f} string-macro={smacro:.4f} CI={[round(x,4) for x in ci]}")
    oof_dump = [[[int(a), int(b), t] for (a, b, t) in sorted(oof[i])] for i in range(n)]
    json.dump({"oof_preds": oof_dump,
               "gp_cache": args.gp_cache, "oof_micro": round(micro, 4), "oof_macro": round(macro, 4),
               "oof_string_macro": round(smacro, 4), "ci": [round(x, 4) for x in ci],
               "chosen_k": chosen},
              open(os.path.join(ROOT, args.output), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved:", args.output)


if __name__ == "__main__":
    main()
