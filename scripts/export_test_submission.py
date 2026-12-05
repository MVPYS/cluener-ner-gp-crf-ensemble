# -*- coding: utf-8 -*-
"""生成 CLUENER 官方线上提交文件（最优集成：clean4 GP + CRF，k=2.75，票数优先压平）

1) 协议自检：用已有 dev 缓存复算，必须复现 strict micro 0.8218；
2) test 预测投票 + 压平（与 evaluate_official_ablation.py 完全同规则）；
3) 导出官方提交格式 JSONL：{"id": ..., "label": {type: {word: [[s,e],...]}}}
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def tkey(t):
    return TYPES.index(t) if t in TYPES else 99


def vote_flatten(gp_preds, crf_preds, k=2.75, crf_w=1):
    out, all_votes = [], []
    for gp_pm, crf_ps in zip(gp_preds, crf_preds):
        v = defaultdict(int)
        for spans in gp_pm:
            for sp in set(tuple(x) for x in spans):
                v[sp] += 1
        for sp in set(tuple(x) for x in crf_ps):
            v[sp] += crf_w
        kept_set = {sp for sp, c in v.items() if c >= k}
        order = sorted(kept_set, key=lambda x: (-v[x], -(x[1] - x[0]), x[0], tkey(x[2])))
        kept, used = [], set()
        for (a, b, t) in order:
            if any(p in used for p in range(a, b + 1)):
                continue
            kept.append((a, b, t))
            used.update(range(a, b + 1))
        out.append(kept)
        all_votes.append(v)
    return out


def strict_micro(preds, gold):
    tp = fp = fn = 0
    for ps, gs in zip(preds, gold):
        ps, gs = set(ps), set(gs)
        tp += len(ps & gs); fp += len(ps - gs); fn += len(gs - ps)
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9)


def main():
    # ---- 1) dev 协议自检 ----
    dev = json.load(open(os.path.join(BASE, "data/processed/dev.json"), encoding="utf-8"))
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s["entities"]} for s in dev]
    gp_dev = json.load(open(os.path.join(BASE, "outputs/gp_char/gp_char_pred_cache.json"), encoding="utf-8"))["preds"]
    crf_dev = json.load(open(os.path.join(BASE, "outputs/crf_char/crf_char_pred_spans.json"), encoding="utf-8"))["preds"]
    f1_dev = strict_micro(vote_flatten(gp_dev, crf_dev), gold)
    print(f"[协议自检] dev strict micro = {f1_dev:.4f} (期望 0.8218)")
    assert abs(f1_dev - 0.8218) < 5e-5, "协议自检失败：投票/压平规则与定稿不一致"

    # ---- 2) test 投票 + 压平 ----
    test = json.load(open(os.path.join(BASE, "data/processed/test_for_pred.json"), encoding="utf-8"))
    gp_test = json.load(open(os.path.join(BASE, "outputs/gp_char/gp_test_pred_cache.json"), encoding="utf-8"))["preds"]
    crf_test = json.load(open(os.path.join(BASE, "outputs/crf_char/crf_test_pred_spans.json"), encoding="utf-8"))["preds"]
    assert len(test) == len(gp_test) == len(crf_test) == 1345
    flat = vote_flatten(gp_test, crf_test)

    # ---- 3) 官方提交格式 ----
    os.makedirs(os.path.join(BASE, "outputs/submission"), exist_ok=True)
    dst = os.path.join(BASE, "outputs/submission/cluener_test_submit.json")
    n_ent = 0
    with open(dst, "w", encoding="utf-8") as f:
        for sample, spans in zip(test, flat):
            text = sample["text"]
            label = {}
            for (a, b, t) in spans:
                word = text[a:b + 1]
                label.setdefault(t, {}).setdefault(word, []).append([a, b])
            n_ent += len(spans)
            f.write(json.dumps({"id": sample["id"], "label": label}, ensure_ascii=False) + "\n")
    json.dump({"n_samples": len(test), "n_entities": n_ent, "spans": flat},
              open(os.path.join(BASE, "outputs/submission/test_flat_spans.json"), "w", encoding="utf-8"),
              ensure_ascii=False)
    print(f"[提交文件] {dst}")
    print(f"  样本 {len(test)} | 实体 {n_ent} | 平均 {n_ent/len(test):.2f} 实体/句")


if __name__ == "__main__":
    main()