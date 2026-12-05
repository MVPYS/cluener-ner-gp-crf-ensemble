# -*- coding: utf-8 -*-
"""撤销嵌套设定：预测压平 + 官方口径重评

压平规则（确定性）：每条样本内按 (长度降序, 起点升序, 类型序) 排序，贪心保留互不重叠的 span；
同一 (start,end) 多类型时保留排序在前者。压平后预测可无损表示为 BIO 序列。

评测口径：
  A. 本项目 strict span-micro（对照）
  B. 官方 dev 口径：BIO 实体级、逐类型累计 → micro P/R/F1 + 10 类宏平均
  C. 官方 test 口径（score.py 风格）：句内"实体字符串+类型"精确匹配，逐类型 → 宏平均

预测来源：单模型（clean/w03/CRF）、硬投票集成（含 CRF）、OOF 软融合（最佳）。
"""
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def load_gold():
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    texts = [s["text"] for s in dev]
    return texts, gold


def flatten(pred_sets):
    """压平：去掉重叠 span（保留更长的，其次更靠左的）"""
    out = []
    for ps in pred_sets:
        order = sorted(ps, key=lambda x: (-(x[1] - x[0]), x[0], TYPES.index(x[2]) if x[2] in TYPES else 99))
        kept, used = [], set()
        for (a, b, t) in order:
            if any(k in used for k in range(a, b + 1)):
                continue
            kept.append((a, b, t))
            used.update(range(a, b + 1))
        out.append(set(kept))
    return out


def score_micro(pred_sets, gold):
    tp = fp = fn = 0
    for ps, gs in zip(pred_sets, gold):
        tp += len(ps & gs)
        fp += len(ps - gs)
        fn += len(gs - ps)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r, tp, fp, fn


def score_official(pred_sets, gold):
    """官方 dev 口径：逐类型计数 → micro + 宏平均"""
    per = defaultdict(lambda: [0, 0, 0])   # type -> [tp, fp, fn]
    for ps, gs in zip(pred_sets, gold):
        for e in ps & gs:
            per[e[2]][0] += 1
        for e in ps - gs:
            per[e[2]][1] += 1
        for e in gs - ps:
            per[e[2]][2] += 1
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
    return micro, p, r, sum(f1s) / len(f1s), {t: per[t] for t in TYPES}


def score_official_test(pred_sets, gold, texts):
    """官方 test 口径：句内实体字符串+类型匹配，逐类型 F1 → 宏平均"""
    per = defaultdict(lambda: [0, 0, 0])
    for ps, gs, text in zip(pred_sets, gold, texts):
        pstr = {(text[a:b + 1], t) for (a, b, t) in ps}
        gstr = {(text[a:b + 1], t) for (a, b, t) in gs}
        for e in pstr & gstr:
            per[e[1]][0] += 1
        for e in pstr - gstr:
            per[e[1]][1] += 1
        for e in gstr - pstr:
            per[e[1]][2] += 1
    f1s = []
    for t in TYPES:
        a, b, c = per[t]
        pp = a / max(a + b, 1)
        rr = a / max(a + c, 1)
        f1s.append(2 * pp * rr / max(pp + rr, 1e-9))
    return sum(f1s) / len(f1s), {t: per[t] for t in TYPES}


def main():
    texts, gold = load_gold()
    sources = {}

    cache_clean = json.load(open(os.path.join(ROOT, "outputs/gp_char/gp_char_pred_cache.json"), encoding="utf-8"))
    cache_w03 = json.load(open(os.path.join(ROOT, "outputs/gp_char/w03_pred_cache.json"), encoding="utf-8"))
    crf_raw = json.load(open(os.path.join(ROOT, "outputs/crf_char/crf_char_pred_spans.json"), encoding="utf-8"))
    crf_spans = crf_raw["preds"] if isinstance(crf_raw, dict) else crf_raw

    n = len(gold)
    # 单模型
    sources["GP 干净 seed42"] = [{(int(s[0]), int(s[1]), s[2]) for s in cache_clean["preds"][i][0]}
                              for i in range(n)]
    sources["GP w03 seed42"] = [{(int(s[0]), int(s[1]), s[2]) for s in cache_w03["preds"][i][0]}
                              for i in range(n)]
    sources["CRF 干净"] = [{(int(s[0]), int(s[1]), s[2]) for s in crf_spans[i]} for i in range(n)]

    # 硬投票 clean4 k=2 / clean4+CRF k=3
    clean_models = [[{(int(s[0]), int(s[1]), s[2]) for s in cache_clean["preds"][i][m]}
                     for i in range(n)] for m in range(cache_clean["n_models"])]
    w03_models = [[{(int(s[0]), int(s[1]), s[2]) for s in cache_w03["preds"][i][m]}
                   for i in range(n)] for m in range(cache_w03["n_models"])]

    def hardvote(models, k, crf_w=0):
        out = []
        for i in range(n):
            votes = defaultdict(int)
            for m in models:
                for sp in m[i]:
                    votes[sp] += 1
            if crf_w:
                for sp in sources["CRF 干净"][i]:
                    votes[sp] += crf_w
            out.append({sp for sp, c in votes.items() if c >= k})
        return out

    sources["硬投票 clean4 k=2"] = hardvote(clean_models, 2)
    sources["硬投票 clean4+CRF k=2.75"] = hardvote(clean_models, 2.75, crf_w=1)
    sources["硬投票 w03_4 k=2"] = hardvote(w03_models, 2)

    # 软融合 OOF（最佳）
    sf_path = os.path.join(ROOT, "outputs/ensemble/soft_fusion_all10_recipe.json")
    if os.path.exists(sf_path):
        sf = json.load(open(sf_path, encoding="utf-8"))
        sources["软融合 10GP+CRF (OOF)"] = [{(int(a), int(b), c) for a, b, c in s} for s in sf["oof_preds"]]

    rows = []
    print(f"{'来源':<26}{'原始F1':>9}{'压平后F1':>10}{'官方micro':>11}{'官方macro':>11}{'官方test':>10}")
    for name, ps in sources.items():
        raw_f1 = score_micro(ps, gold)[0]
        flat = flatten(ps)
        f1, p, r, tp, fp, fn = score_micro(flat, gold)
        off_micro, off_p, off_r, off_macro, per = score_official(flat, gold)
        test_macro, _ = score_official_test(flat, gold, texts)
        rows.append({"name": name, "raw_f1": round(raw_f1, 4), "flat_f1": round(f1, 4),
                     "official_micro": round(off_micro, 4), "official_p": round(off_p, 4),
                     "official_r": round(off_r, 4), "official_macro": round(off_macro, 4),
                     "official_test_macro": round(test_macro, 4), "per_type": per})
        print(f"{name:<26}{raw_f1:>9.4f}{f1:>10.4f}{off_micro:>11.4f}{off_macro:>11.4f}{test_macro:>10.4f}")

    dst = os.path.join(ROOT, "outputs/ensemble/official_flat_eval.json")
    json.dump({"protocol": {"flatten": "greedy by (len desc, start asc), non-overlapping",
                            "official_dev": "per-type counts -> micro + macro over 10 types",
                            "official_test": "string+type match per sentence, macro over 10 types"},
               "rows": rows}, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\nsaved:", dst)


if __name__ == "__main__":
    main()
