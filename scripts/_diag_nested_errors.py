# -*- coding: utf-8 -*-
"""零 GPU 分析：gold/预测嵌套率 + OOF 错误分桶

1. gold 嵌套：严格被包含（任意类型）、重叠但不包含、深度分布、按类型
2. 预测嵌套：同上
3. 错误分桶（gold 视角）：exact / type_swap / boundary / missed / not_in_candidates
4. FP 分桶：exact / boundary_overlap / spurious

用法：
  python scripts/_diag_nested_errors.py --pred outputs/ensemble/soft_fusion_clean4_base.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def nested_stats(ents_list, name):
    """ents_list: [ [(s,e,t), ...] ]"""
    total = 0
    contained = 0
    overlap_only = 0
    depth_counter = Counter()
    per_type = defaultdict(lambda: [0, 0])   # type -> [contained, total]
    for ents in ents_list:
        ents = sorted(set(ents))
        for i, (s, e, t) in enumerate(ents):
            total += 1
            per_type[t][1] += 1
            d = 0
            for j, (s2, e2, t2) in enumerate(ents):
                if i == j:
                    continue
                if s2 <= s and e2 >= e and (e2 - s2) > (e - s):
                    d += 1
                elif not (e2 < s or s2 > e) and (s2, e2) != (s, e):
                    pass
            if d > 0:
                contained += 1
                per_type[t][0] += 1
            depth_counter[d] += 1
            # 重叠但不包含（同类型或跨类型）
            if d == 0:
                for j, (s2, e2, t2) in enumerate(ents):
                    if i == j:
                        continue
                    if not (e2 < s or s2 > e) and (s2, e2) != (s, e):
                        overlap_only += 1
                        break
    print(f"\n=== {name} ===", flush=True)
    print(f"  实体总数: {total}")
    print(f"  被更长实体严格包含: {contained} ({contained/max(total,1)*100:.2f}%)")
    print(f"  仅重叠不包含: {overlap_only} ({overlap_only/max(total,1)*100:.2f}%)")
    print("  包含深度分布:", dict(sorted(depth_counter.items())))
    print("  按类型（被包含/总数）:")
    for t in sorted(per_type):
        c, n = per_type[t]
        print(f"    {t:<13} {c:4d}/{n:4d} = {c/max(n,1)*100:.1f}%")
    return {"total": total, "contained": contained, "overlap_only": overlap_only,
            "depth": dict(sorted(depth_counter.items())),
            "per_type": {t: v for t, v in per_type.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="outputs/ensemble/soft_fusion_clean4_base.json")
    ap.add_argument("--candidates", default="outputs/ensemble/candidates_all10.npz")
    args = ap.parse_args()

    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    gold = [[(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3] for s in dev]
    pred_data = json.load(open(os.path.join(ROOT, args.pred), encoding="utf-8"))
    pred = [[(int(a), int(b), c) for a, b, c in s] for s in pred_data["oof_preds"]]

    g = nested_stats(gold, "GOLD (dev 1343)")
    p = nested_stats(pred, "PRED (OOF, " + os.path.basename(args.pred) + ")")

    # 候选覆盖：gold 中从未出现在候选集的实体
    z = np.load(os.path.join(ROOT, args.candidates), allow_pickle=True)
    type_names = [str(x) for x in z["type_names"]]
    cand_by_sid = defaultdict(set)
    for k in range(len(z["sid"])):
        cand_by_sid[int(z["sid"][k])].add((int(z["start"][k]), int(z["end"][k]), type_names[int(z["type_idx"][k])]))

    buckets = Counter()
    per_type_bucket = defaultdict(Counter)
    missed_examples = []
    for s in range(len(gold)):
        gset = set(gold[s])
        pset = set(pred[s])
        gold_by_span = {(a, b): t for (a, b, t) in gset}
        pred_by_span = {(a, b): t for (a, b, t) in pset}
        for (a, b, t) in gset:
            pt = pred_by_span.get((a, b))
            if pt == t:
                buckets["exact"] += 1
                per_type_bucket[t]["exact"] += 1
            elif pt is not None and pt != t:
                buckets["type_swap"] += 1
                per_type_bucket[t]["type_swap"] += 1
            else:
                same_type_overlap = any(not (b2 < a or a2 > b) and tt == t for (a2, b2, tt) in pset)
                if same_type_overlap:
                    buckets["boundary"] += 1
                    per_type_bucket[t]["boundary"] += 1
                else:
                    if (a, b, t) not in cand_by_sid[s]:
                        buckets["missed_not_in_candidates"] += 1
                        per_type_bucket[t]["missed_not_in_cand"] += 1
                    else:
                        buckets["missed"] += 1
                        per_type_bucket[t]["missed"] += 1
                        if len(missed_examples) < 8:
                            missed_examples.append((dev[s]["text"][:40], a, b, t))

    # FP 分桶
    fp = Counter()
    for s in range(len(gold)):
        gset = set(gold[s])
        gspans = {(a, b): t for (a, b, t) in gset}
        for (a, b, t) in set(pred[s]):
            if (a, b, t) in gset:
                continue
            if (a, b) in gspans:
                fp["type_swap"] += 1
            elif any(not (b2 < a or a2 > b) and tt == t for (a2, b2, tt) in gset):
                fp["boundary"] += 1
            else:
                fp["spurious"] += 1

    tot_gold = sum(buckets.values())
    print("\n=== gold 视角错误分桶 ===", flush=True)
    for k in ("exact", "type_swap", "boundary", "missed", "missed_not_in_candidates"):
        v = buckets[k]
        print(f"  {k:<26} {v:5d}  ({v/max(tot_gold,1)*100:5.2f}%)")
    print("\n=== 按类型（主要错误） ===", flush=True)
    for t in sorted(per_type_bucket):
        c = per_type_bucket[t]
        n = sum(c.values())
        print(f"  {t:<13} exact={c['exact']:4d} type={c['type_swap']:3d} bound={c['boundary']:4d} "
              f"miss={c['missed']:4d} miss_nocate={c['missed_not_in_cand']:3d}  (n={n})")
    print("\n=== FP 分桶 ===", flush=True)
    tot_fp = sum(fp.values())
    for k, v in fp.items():
        print(f"  {k:<16} {v:5d}  ({v/max(tot_fp,1)*100:5.2f}%)")
    print("\n漏检样例（前 8 条）:", flush=True)
    for text, a, b, t in missed_examples:
        print(f"  {t} [{a},{b}] {text}")

    out = {"gold_nested": g, "pred_nested": p, "gold_buckets": dict(buckets),
           "gold_buckets_per_type": {t: dict(c) for t, c in per_type_bucket.items()},
           "fp_buckets": dict(fp)}
    dst = os.path.join(ROOT, "outputs/ensemble/nested_error_analysis.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nsaved:", dst, flush=True)


if __name__ == "__main__":
    main()
