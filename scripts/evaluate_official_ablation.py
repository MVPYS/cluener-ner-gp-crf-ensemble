# -*- coding: utf-8 -*-
"""官方口径三级消融（单模型 / 集成 / 压平策略）+ test 口径差异分解

单模型用分数（logit）优先压平；集成用票数优先压平；两者都带类型 tie-breaker（可复现）。
另量化：test 口径相对 dev 口径的增益来自 "忽略位置" 与 "句内同串去重"，而非边界宽容。
"""
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def load_dev():
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    return [s["text"] for s in dev], gold


def greedy_flatten(cands, keyfn):
    """cands: iterable of (a,b,t)；keyfn 越小越优先"""
    kept, used = [], set()
    for (a, b, t) in sorted(cands, key=keyfn):
        if any(k in used for k in range(a, b + 1)):
            continue
        kept.append((a, b, t))
        used.update(range(a, b + 1))
    return set(kept)


def tkey(t):
    return TYPES.index(t) if t in TYPES else 99


def spans_from_score_json(rel, threshold=0.0):
    """score_dump 的 token 坐标 -> 字符坐标；取 logit>=threshold 的候选，分数优先压平"""
    d = json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))
    out = []
    for cands in d["samples"]:
        items = [((int(a) - 1, int(b) - 1, TYPES[int(c)]), float(lg)) for (a, b, c, lg) in cands
                 if float(lg) >= threshold and int(b) >= int(a)]
        out.append(greedy_flatten([it[0] for it in items],
                                  keyfn=lambda x: (-dict((k, v) for k, v in items)[x], -x[1] + x[0],
                                                   x[0], tkey(x[2]))))
    return out


def counts(pred_sets, gold, texts=None, mode="span"):
    per = defaultdict(lambda: [0, 0, 0])
    for i, (ps, gs) in enumerate(zip(pred_sets, gold)):
        if mode == "test":
            text = texts[i]
            p_ = {(text[a:b + 1], t) for (a, b, t) in ps}
            g_ = {(text[a:b + 1], t) for (a, b, t) in gs}
            ti = 1
        else:
            p_, g_ = ps, gs
            ti = 2
        for e in p_ & g_:
            per[e[ti]][0] += 1
        for e in p_ - g_:
            per[e[ti]][1] += 1
        for e in g_ - p_:
            per[e[ti]][2] += 1
    return per


def summarize(per):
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
    return micro, sum(f1s) / len(f1s), tp, fp, fn


def main():
    texts, gold = load_dev()
    n = len(gold)
    rows = []

    # ---------- 单模型：分数优先压平
    single = [
        ("GP 干净 s42（分数压平）", "outputs/gp_char/scores_gp_clean_seed42.json"),
        ("GP w03 s42（分数压平）", "outputs/gp_char/scores_gp_w03_seed42.json"),
        ("GP recipe s42（分数压平）", "outputs/gp_char/scores_gp_recipe_seed42.json"),
    ]
    for name, rel in single:
        if not os.path.exists(os.path.join(ROOT, rel)):
            print("skip", name)
            continue
        ps = spans_from_score_json(rel)
        micro, macro, tp, fp, fn = summarize(counts(ps, gold))
        test_macro = summarize(counts(ps, gold, texts, "test"))[1]
        rows.append({"level": "single", "name": name, "micro": round(micro, 4),
                     "macro": round(macro, 4), "test": round(test_macro, 4)})
        print(f"{name:<26} micro={micro:.4f} macro={macro:.4f} test={test_macro:.4f}")

    # ---------- 单模型 CRF（天然平坦）
    crf = json.load(open(os.path.join(ROOT, "outputs/crf_char/crf_char_pred_spans.json"), encoding="utf-8"))
    crf_ps = [{(int(s[0]), int(s[1]), s[2]) for s in crf["preds"][i]} for i in range(n)]
    micro, macro, *_ = summarize(counts(crf_ps, gold))
    test_macro = summarize(counts(crf_ps, gold, texts, "test"))[1]
    rows.append({"level": "single", "name": "CRF 干净（天然平坦）", "micro": round(micro, 4),
                 "macro": round(macro, 4), "test": round(test_macro, 4)})
    print(f"{'CRF 干净（天然平坦）':<26} micro={micro:.4f} macro={macro:.4f} test={test_macro:.4f}")

    # ---------- 集成：票数优先压平
    cc = json.load(open(os.path.join(ROOT, "outputs/gp_char/gp_char_pred_cache.json"), encoding="utf-8"))
    models = [[{(int(s[0]), int(s[1]), s[2]) for s in cc["preds"][i][m]} for i in range(n)]
              for m in range(cc["n_models"])]
    for name, k, crf_w in (("集成 clean4 k=2", 2, 0), ("集成 clean4+CRF k=2.75", 2.75, 1)):
        preds, votes = [], []
        for i in range(n):
            v = defaultdict(int)
            for m in models:
                for sp in m[i]:
                    v[sp] += 1
            if crf_w:
                for sp in crf_ps[i]:
                    v[sp] += crf_w
            preds.append({sp for sp, c in v.items() if c >= k})
            votes.append(v)
        flat = [greedy_flatten(ps, keyfn=lambda x: (-votes[i].get(x, 0), -(x[1] - x[0]), x[0], tkey(x[2])))
                for i, ps in enumerate(preds)]
        micro, macro, *_ = summarize(counts(flat, gold))
        test_macro = summarize(counts(flat, gold, texts, "test"))[1]
        rows.append({"level": "ensemble", "name": name + "（票数压平）", "micro": round(micro, 4),
                     "macro": round(macro, 4), "test": round(test_macro, 4)})
        print(f"{name:<26} micro={micro:.4f} macro={macro:.4f} test={test_macro:.4f}")

    json.dump({"rows": rows,
               "note": "口径差异分解（位置/去重）见 outputs/ensemble/metric_gap_decomposition.json，"
                       "由 scripts/_diag_metric_gap.py 生成（本脚本不再计算，避免过计）"},
              open(os.path.join(ROOT, "outputs/ensemble/official_ablation_3level.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved outputs/ensemble/official_ablation_3level.json")


if __name__ == "__main__":
    main()
