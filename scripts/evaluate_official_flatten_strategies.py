# -*- coding: utf-8 -*-
"""在官方口径下比较两种压平策略：按长度 / 按票数（vote-aware）"""
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def load_gold():
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    return [s["text"] for s in dev], gold


def flatten_by_len(pred_sets):
    out = []
    for ps in pred_sets:
        order = sorted(ps, key=lambda x: (-(x[1] - x[0]), x[0],
                                          TYPES.index(x[2]) if x[2] in TYPES else 99))
        kept, used = [], set()
        for (a, b, t) in order:
            if any(k in used for k in range(a, b + 1)):
                continue
            kept.append((a, b, t))
            used.update(range(a, b + 1))
        out.append(set(kept))
    return out


def flatten_by_vote(pred_sets, votes_per_sample):
    out = []
    for ps, votes in zip(pred_sets, votes_per_sample):
        order = sorted(ps, key=lambda x: (-votes.get(x, 0), -(x[1] - x[0]), x[0],
                                          TYPES.index(x[2]) if x[2] in TYPES else 99))
        kept, used = [], set()
        for (a, b, t) in order:
            if any(k in used for k in range(a, b + 1)):
                continue
            kept.append((a, b, t))
            used.update(range(a, b + 1))
        out.append(set(kept))
    return out


def official(pred_sets, gold, texts=None, test_mode=False):
    per = defaultdict(lambda: [0, 0, 0])
    for i, (ps, gs) in enumerate(zip(pred_sets, gold)):
        if test_mode:
            text = texts[i]
            pstr = {(text[a:b + 1], t) for (a, b, t) in ps}
            gstr = {(text[a:b + 1], t) for (a, b, t) in gs}
        else:
            pstr, gstr = ps, gs
        ti = 1 if test_mode else 2
        for e in pstr & gstr:
            per[e[ti]][0] += 1
        for e in pstr - gstr:
            per[e[ti]][1] += 1
        for e in gstr - pstr:
            per[e[ti]][2] += 1
    tp = sum(v[0] for v in per.values())
    fp = sum(v[1] for v in per.values())
    fn = sum(v[2] for v in per.values())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    micro = 2 * p * r / max(p + r, 1e-9)
    f1s = []
    for t in TYPES:
        a, b, c = per[t]
        pp = a / max(a + b, 1)
        rr = a / max(a + c, 1)
        f1s.append(2 * pp * rr / max(pp + rr, 1e-9))
    return micro, sum(f1s) / len(f1s)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--crf-spans", default="outputs/crf_char/crf_char_pred_spans.json",
                    help="CRF dev span 预测文件（默认 fp16 基线）")
    args = ap.parse_args()
    texts, gold = load_gold()
    n = len(gold)
    cc = json.load(open(os.path.join(ROOT, "outputs/gp_char/gp_char_pred_cache.json"), encoding="utf-8"))
    cw = json.load(open(os.path.join(ROOT, "outputs/gp_char/w03_pred_cache.json"), encoding="utf-8"))
    crf = json.load(open(os.path.join(ROOT, args.crf_spans), encoding="utf-8"))
    crf_ps = [{(int(s[0]), int(s[1]), s[2]) for s in crf["preds"][i]} for i in range(n)]

    clean_models = [[{(int(s[0]), int(s[1]), s[2]) for s in cc["preds"][i][m]} for i in range(n)]
                    for m in range(cc["n_models"])]
    w03_models = [[{(int(s[0]), int(s[1]), s[2]) for s in cw["preds"][i][m]} for i in range(n)]
                  for m in range(cw["n_models"])]

    def vote_sets(models, k, crf_w=0):
        sets, votes = [], []
        for i in range(n):
            v = defaultdict(int)
            for m in models:
                for sp in m[i]:
                    v[sp] += 1
            if crf_w:
                for sp in crf_ps[i]:
                    v[sp] += crf_w
            sets.append({sp for sp, c in v.items() if c >= k})
            votes.append(v)
        return sets, votes

    rows = []
    for name, models, k, cw_ in (("clean4 k=2", clean_models, 2, 0),
                                 ("clean4+CRF k=2.75", clean_models, 2.75, 1),
                                 ("w03_4 k=2", w03_models, 2, 0)):
        raw_sets, votes = vote_sets(models, k, cw_)
        for strategy in ("len", "vote"):
            flat = flatten_by_len(raw_sets) if strategy == "len" else flatten_by_vote(raw_sets, votes)
            micro, macro = official(flat, gold)
            # official() 返回 (micro, macro)；test 口径论文报宏平均
            _, test_macro = official(flat, gold, texts, test_mode=True)
            rows.append({"name": name, "flatten": strategy, "official_micro": round(micro, 4),
                         "official_macro": round(macro, 4), "official_test_macro": round(test_macro, 4)})
            print(f"{name:<20}{strategy:<6} official_micro={micro:.4f} macro={macro:.4f} test={test_macro:.4f}")

    json.dump(rows, open(os.path.join(ROOT, "outputs/ensemble/official_flatten_strategies.json"),
                         "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved outputs/ensemble/official_flatten_strategies.json")


if __name__ == "__main__":
    main()
