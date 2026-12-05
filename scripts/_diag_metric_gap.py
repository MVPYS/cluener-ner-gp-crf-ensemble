# -*- coding: utf-8 -*-
"""口径分解（严格三档计数）

A. 位置+类型（dev 口径，span 级）
B. 字符串+类型，不去重（多重集匹配：tp = Σ min(pred_cnt, gold_cnt)）
C. 字符串+类型，句内去重（官方 test 口径）

A→B = 忽略位置的影响；B→C = 句内去重的影响。
"""
import json
import os
from collections import defaultdict, Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def tkey(t):
    return TYPES.index(t) if t in TYPES else 99


def greedy(cands, keyfn):
    kept, used = [], set()
    for (a, b, t) in sorted(cands, key=keyfn):
        if any(k in used for k in range(a, b + 1)):
            continue
        kept.append((a, b, t))
        used.update(range(a, b + 1))
    return set(kept)


def f1_micro(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def main():
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    texts = [s["text"] for s in dev]
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    n = len(gold)

    cc = json.load(open(os.path.join(ROOT, "outputs/gp_char/gp_char_pred_cache.json"), encoding="utf-8"))
    crf = json.load(open(os.path.join(ROOT, "outputs/crf_char/crf_char_pred_spans.json"), encoding="utf-8"))
    crf_ps = [{(int(s[0]), int(s[1]), s[2]) for s in crf["preds"][i]} for i in range(n)]
    models = [[{(int(s[0]), int(s[1]), s[2]) for s in cc["preds"][i][m]} for i in range(n)]
              for m in range(cc["n_models"])]

    flat = []
    for i in range(n):
        v = defaultdict(int)
        for m in models:
            for sp in m[i]:
                v[sp] += 1
        for sp in crf_ps[i]:
            v[sp] += 1
        ps = {sp for sp, c in v.items() if c >= 2.75}
        flat.append(greedy(ps, keyfn=lambda x: (-v.get(x, 0), -(x[1] - x[0]), x[0], tkey(x[2]))))

    # A: 位置+类型
    tpA = fpA = fnA = 0
    for i in range(n):
        tpA += len(flat[i] & gold[i])
        fpA += len(flat[i] - gold[i])
        fnA += len(gold[i] - flat[i])

    # B / C: 字符串口径
    tpB = fpB = fnB = 0
    tpC = fpC = fnC = 0
    for i in range(n):
        text = texts[i]
        pc = Counter((text[a:b + 1], t) for (a, b, t) in flat[i])
        gc = Counter((text[a:b + 1], t) for (a, b, t) in gold[i])
        # B: 多重集
        keys = set(pc) | set(gc)
        tpb = sum(min(pc[k], gc[k]) for k in keys)
        tpB += tpb
        fpB += sum(pc.values()) - tpb
        fnB += sum(gc.values()) - tpb
        # C: 句内去重（每个 (str,type) 只算 1）
        tpC += len(set(pc) & set(gc))
        fpC += len(set(pc) - set(gc))
        fnC += len(set(gc) - set(pc))

    a = f1_micro(tpA, fpA, fnA)
    b = f1_micro(tpB, fpB, fnB)
    c = f1_micro(tpC, fpC, fnC)
    print("A 位置+类型        : F1=%.4f  TP=%d FP=%d FN=%d" % (a[0], tpA, fpA, fnA))
    print("B 字符串·不去重    : F1=%.4f  TP=%d FP=%d FN=%d   (A→B 忽略位置: %+.4f)" % (b[0], tpB, fpB, fnB, b[0] - a[0]))
    print("C 字符串·句内去重  : F1=%.4f  TP=%d FP=%d FN=%d   (B→C 去重: %+.4f)" % (c[0], tpC, fpC, fnC, c[0] - b[0]))
    print("总差异 A→C: %+.4f" % (c[0] - a[0]))

    # 跨位置匹配与重复串
    cross = 0
    for i in range(n):
        text = texts[i]
        pp = defaultdict(list)
        for (a_, b_, t) in flat[i]:
            pp[(text[a_:b_ + 1], t)].append((a_, b_))
        gp = defaultdict(list)
        for (a_, b_, t) in gold[i]:
            gp[(text[a_:b_ + 1], t)].append((a_, b_))
        for k, ps in pp.items():
            if k in gp and not (set(ps) & set(gp[k])):
                cross += 1
    dup = sum(v - 1 for i in range(n) for v in
              Counter((texts[i][a:b + 1], t) for (a, b, t) in gold[i]).values() if v > 1)
    print(f"\n跨位置匹配（key 级，位置全不重合）: {cross}")
    print(f"gold 句内同串重复实体（超出首次的条数）: {dup}")

    json.dump({"A_position_type": {"f1": round(a[0], 4), "tp": tpA, "fp": fpA, "fn": fnA},
               "B_string_no_dedup": {"f1": round(b[0], 4), "tp": tpB, "fp": fpB, "fn": fnB},
               "C_string_dedup": {"f1": round(c[0], 4), "tp": tpC, "fp": fpC, "fn": fnC},
               "delta_position_ignored": round(b[0] - a[0], 4),
               "delta_dedup": round(c[0] - b[0], 4),
               "cross_position_keys": cross, "gold_dup_string_entities": dup},
              open(os.path.join(ROOT, "outputs/ensemble/metric_gap_decomposition.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved outputs/ensemble/metric_gap_decomposition.json")


if __name__ == "__main__":
    main()
