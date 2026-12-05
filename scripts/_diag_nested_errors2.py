# -*- coding: utf-8 -*-
"""嵌套率 + 错误分桶（带进度打印，避免长静默）"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def overlap_profile(ents_list, name):
    total = contained = partial = 0
    depth = Counter()
    per_type = defaultdict(lambda: [0, 0])
    for ents in ents_list:
        ents = sorted(set(ents))
        m = len(ents)
        for i in range(m):
            s, e, t = ents[i]
            total += 1
            per_type[t][1] += 1
            d = 0
            p = 0
            for j in range(m):
                if i == j:
                    continue
                s2, e2, _ = ents[j]
                if s2 <= s and e2 >= e and (e2 - s2) > (e - s):
                    d += 1
                elif not (e2 < s or s2 > e) and (s2, e2) != (s, e):
                    p += 1
            depth[d] += 1
            if d:
                contained += 1
                per_type[t][0] += 1
            if p and not d:
                partial += 1
    print(f"\n=== {name} ===", flush=True)
    print(f"  实体总数 {total}", flush=True)
    print(f"  严格包含 {contained} ({contained/max(total,1)*100:.2f}%)", flush=True)
    print(f"  仅部分重叠 {partial} ({partial/max(total,1)*100:.2f}%)", flush=True)
    print(f"  深度分布 {dict(sorted(depth.items()))}", flush=True)
    for t in sorted(per_type):
        c, n = per_type[t]
        print(f"    {t:<13} {c:4d}/{n:4d} = {c/max(n,1)*100:5.1f}%", flush=True)
    return {"total": total, "contained": contained, "partial": partial,
            "depth": dict(sorted(depth.items())), "per_type": {t: v for t, v in per_type.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="outputs/ensemble/soft_fusion_clean4_base.json")
    ap.add_argument("--candidates", default="outputs/ensemble/candidates_all10.npz")
    args = ap.parse_args()

    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    gold = [[(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3] for s in dev]
    print("dev loaded", len(gold), flush=True)
    g = overlap_profile(gold, "GOLD (dev 1343)")

    pdj = json.load(open(os.path.join(ROOT, args.pred), encoding="utf-8"))
    pred = [[(int(a), int(b), str(c)) for a, b, c in s] for s in pdj["oof_preds"]]
    print("pred loaded", sum(len(s) for s in pred), flush=True)
    p = overlap_profile(pred, "PRED (OOF)")

    # 候选覆盖
    z = np.load(os.path.join(ROOT, args.candidates), allow_pickle=True)
    type_names = [str(x) for x in z["type_names"]]
    cand = defaultdict(set)
    for k in range(len(z["sid"])):
        cand[int(z["sid"][k])].add((int(z["start"][k]), int(z["end"][k]), type_names[int(z["type_idx"][k])]))
    print("candidates loaded", len(z["sid"]), flush=True)

    buckets = Counter()
    per_type = defaultdict(Counter)
    missed_samples = []
    for s in range(len(gold)):
        gset = set(gold[s])
        pset = set(pred[s])
        pspan = {(a, b): t for (a, b, t) in pset}
        for (a, b, t) in gset:
            pt = pspan.get((a, b))
            if pt == t:
                k = "exact"
            elif pt is not None:
                k = "type_swap"
            elif any((not (b2 < a or a2 > b)) and tt == t for (a2, b2, tt) in pset):
                k = "boundary"
            elif (a, b, t) not in cand[s]:
                k = "missed_not_in_candidates"
            else:
                k = "missed"
            buckets[k] += 1
            per_type[t][k] += 1
            if k == "missed" and len(missed_samples) < 6:
                missed_samples.append((dev[s]["text"][:36], a, b, t))
    tot = sum(buckets.values())
    print(f"\n=== gold 视角错误分桶（总 {tot}）===", flush=True)
    for k in ("exact", "type_swap", "boundary", "missed", "missed_not_in_candidates"):
        v = buckets[k]
        print(f"  {k:<26} {v:5d} ({v/max(tot,1)*100:5.2f}%)", flush=True)
    print("\n=== 按类型 ===", flush=True)
    for t in sorted(per_type):
        c = per_type[t]
        print(f"  {t:<13} exact={c['exact']:4d} type={c['type_swap']:3d} bound={c['boundary']:4d} "
              f"miss={c['missed']:4d} miss_cand={c['missed_not_in_candidates']:3d}", flush=True)

    fp = Counter()
    for s in range(len(gold)):
        gset = set(gold[s])
        gspan = {(a, b): t for (a, b, t) in gset}
        for (a, b, t) in set(pred[s]):
            if (a, b, t) in gset:
                continue
            if (a, b) in gspan:
                fp["type_swap"] += 1
            elif any((not (b2 < a or a2 > b)) and tt == t for (a2, b2, tt) in gset):
                fp["boundary"] += 1
            else:
                fp["spurious"] += 1
    print(f"\n=== FP 分桶（总 {sum(fp.values())}）===", flush=True)
    for k, v in fp.items():
        print(f"  {k:<12} {v:5d} ({v/max(sum(fp.values()),1)*100:5.2f}%)", flush=True)

    print("\n漏检样例：", flush=True)
    for text, a, b, t in missed_samples:
        print(f"  {t} [{a},{b}] {text}", flush=True)

    out = {"gold": g, "pred": p, "gold_buckets": dict(buckets),
           "gold_buckets_per_type": {t: dict(c) for t, c in per_type.items()},
           "fp_buckets": dict(fp)}
    dst = os.path.join(ROOT, "outputs/ensemble/nested_error_analysis.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nsaved:", dst, flush=True)


if __name__ == "__main__":
    main()
