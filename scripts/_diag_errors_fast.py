# -*- coding: utf-8 -*-
"""错误分桶（不加载候选 npz，快速版）+ train/dev 嵌套率核对"""
import json
import os
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "outputs/ensemble/soft_fusion_clean4_base.json")


def load_ents(path):
    data = json.load(open(path, encoding="utf-8"))
    return [[(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3] for s in data], data


def nested_rate(ents_list, name):
    tot = cont = part = 0
    for ents in ents_list:
        ents = sorted(set(ents))
        m = len(ents)
        for i in range(m):
            a, b, _ = ents[i]
            tot += 1
            d = p = 0
            for j in range(m):
                if i == j:
                    continue
                a2, b2, _ = ents[j]
                if a2 <= a and b2 >= b and (b2 - a2) > (b - a):
                    d += 1
                elif not (b2 < a or a2 > b) and (a2, b2) != (a, b):
                    p += 1
            if d:
                cont += 1
            elif p:
                part += 1
    print(f"{name}: 总数 {tot}, 严格包含 {cont} ({cont/max(tot,1)*100:.2f}%), 仅重叠 {part} ({part/max(tot,1)*100:.2f}%)", flush=True)
    return {"total": tot, "contained": cont, "partial": part}


def main():
    tr, _ = load_ents(os.path.join(ROOT, "data/processed/train.json"))
    dv, dev = load_ents(os.path.join(ROOT, "data/processed/dev.json"))
    print("== 嵌套率核对 ==", flush=True)
    tr_s = nested_rate(tr, "train")
    dv_s = nested_rate(dv, "dev(gold)")

    pdj = json.load(open(PRED, encoding="utf-8"))
    pred = [[(int(a), int(b), str(c)) for a, b, c in s] for s in pdj["oof_preds"]]
    pd_s = nested_rate(pred, "pred(OOF)")

    buckets = Counter()
    per_type = defaultdict(Counter)
    samples = []
    for s in range(len(dv)):
        gset, pset = set(dv[s]), set(pred[s])
        pspan = {(a, b): t for (a, b, t) in pset}
        for (a, b, t) in gset:
            pt = pspan.get((a, b))
            if pt == t:
                k = "exact"
            elif pt is not None:
                k = "type_swap"
            elif any((not (b2 < a or a2 > b)) and tt == t for (a2, b2, tt) in pset):
                k = "boundary"
            else:
                k = "missed"
                if len(samples) < 6:
                    samples.append((dev[s]["text"][:36], a, b, t))
            buckets[k] += 1
            per_type[t][k] += 1

    fp = Counter()
    for s in range(len(dv)):
        gset = set(dv[s])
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

    tot = sum(buckets.values())
    print(f"\n== gold 视角分桶（总 {tot}）==", flush=True)
    for k in ("exact", "type_swap", "boundary", "missed"):
        v = buckets[k]
        print(f"  {k:<12} {v:5d} ({v/max(tot,1)*100:5.2f}%)", flush=True)
    print("\n== 按类型 ==", flush=True)
    for t in sorted(per_type):
        c = per_type[t]
        n = sum(c.values())
        print(f"  {t:<13} n={n:4d} exact={c['exact']:4d} type={c['type_swap']:3d} bound={c['boundary']:4d} miss={c['missed']:4d}", flush=True)
    totfp = sum(fp.values())
    print(f"\n== FP 分桶（总 {totfp}）==", flush=True)
    for k, v in fp.items():
        print(f"  {k:<12} {v:5d} ({v/max(totfp,1)*100:5.2f}%)", flush=True)
    print("\n漏检样例：", flush=True)
    for text, a, b, t in samples:
        print(f"  {t} [{a},{b}] {text}", flush=True)

    out = {"train_nested": tr_s, "dev_gold_nested": dv_s, "pred_nested": pd_s,
           "gold_buckets": dict(buckets),
           "gold_buckets_per_type": {t: dict(c) for t, c in per_type.items()},
           "fp_buckets": dict(fp)}
    dst = os.path.join(ROOT, "outputs/ensemble/nested_error_analysis.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved:", dst, flush=True)


if __name__ == "__main__":
    main()
