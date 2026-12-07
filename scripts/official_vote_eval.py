# -*- coding: utf-8 -*-
"""通用集成评测：GP 缓存 ×（可选）CRF → 硬投票 → 票数压平 → dev 三口径

用法：
  python scripts/official_vote_eval.py --gp-cache outputs/gp_char/w03_pred_cache.json \
      --gp-k 2 --crf-spans outputs/crf_char/crf_char_pred_spans.json --crf-w 1 \
      --output outputs/ensemble/vote_eval_w03_crf.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gp-cache", required=True)
    ap.add_argument("--gp-k", type=float, default=2.0)
    ap.add_argument("--crf-spans", default="")
    ap.add_argument("--crf-w", type=float, default=1.0)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    texts = [s["text"] for s in dev]
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    n = len(gold)

    cache = json.load(open(os.path.join(ROOT, args.gp_cache), encoding="utf-8"))
    n_models = cache["n_models"]
    crf_sets = None
    if args.crf_spans:
        c = json.load(open(os.path.join(ROOT, args.crf_spans), encoding="utf-8"))
        crf_sets = [{(int(s[0]), int(s[1]), s[2]) for s in x} for x in c["preds"]]

    preds = []
    for i in range(n):
        votes = defaultdict(int)
        for m in range(n_models):
            for sp in cache["preds"][i][m]:
                votes[(int(sp[0]), int(sp[1]), sp[2])] += 1
        if crf_sets is not None and args.crf_w:
            for sp in crf_sets[i]:
                votes[sp] += args.crf_w
        kept = {sp for sp, c in votes.items() if c >= args.gp_k}
        # 票数优先压平
        flat, used = [], set()
        for (a, b, t) in sorted(kept, key=lambda x: (-votes[x], -(x[1] - x[0]), x[0], tk(x[2]))):
            if any(k in used for k in range(a, b + 1)):
                continue
            flat.append((a, b, t))
            used.update(range(a, b + 1))
        preds.append(set(flat))

    tp = fp = fn = 0
    for p, g in zip(preds, gold):
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    micro = f1(tp, fp, fn)

    per = {t: [0, 0, 0] for t in TYPES}
    for p, g in zip(preds, gold):
        for e in p & g:
            per[e[2]][0] += 1
        for e in p - g:
            per[e[2]][1] += 1
        for e in g - p:
            per[e[2]][2] += 1
    macro = sum(f1(*per[t])[0] for t in TYPES) / 10

    per_s = {t: [0, 0, 0] for t in TYPES}
    for i, (p, g) in enumerate(zip(preds, gold)):
        text = texts[i]
        ps = {(text[a:b + 1], t) for (a, b, t) in p}
        gs = {(text[a:b + 1], t) for (a, b, t) in g}
        for e in ps & gs:
            per_s[e[1]][0] += 1
        for e in ps - gs:
            per_s[e[1]][1] += 1
        for e in gs - ps:
            per_s[e[1]][2] += 1
    smacro = sum(f1(*per_s[t])[0] for t in TYPES) / 10

    tag = f"{os.path.basename(args.gp_cache)} k={args.gp_k}" + (
        f" +CRF(w={args.crf_w})" if crf_sets is not None and args.crf_w else "")
    print(f"{tag}")
    print(f"  dev micro        = {micro[0]:.4f}  (P {micro[1]:.4f} / R {micro[2]:.4f}, TP {tp} FP {fp} FN {fn})")
    print(f"  dev macro        = {macro:.4f}")
    print(f"  dev string-macro = {smacro:.4f}")

    json.dump({"gp_cache": args.gp_cache, "gp_k": args.gp_k, "crf": args.crf_spans,
               "crf_w": args.crf_w, "dev_micro": round(micro[0], 4),
               "dev_macro": round(macro, 4), "dev_string_macro": round(smacro, 4),
               "tp": tp, "fp": fp, "fn": fn,
               "preds": [[[int(a), int(b), t] for (a, b, t) in sorted(p)] for p in preds]},
              open(os.path.join(ROOT, args.output), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("saved:", args.output)


if __name__ == "__main__":
    main()
