# -*- coding: utf-8 -*-
"""跨架构集成：GP 多 seed 投票 + CRF 预测（加权投票）

vote(span) = Σ_{GP 模型含该 span} 1 + crf_weight × [CRF 预测该 span]
保留 vote ≥ min_vote 的 span；crf_weight 可按类型覆写（--type-crf，例如 {"game": 1.0}）。

用法（在 NER-Knowledge-Enhancement 目录下）：
    python scripts/cross_ensemble.py ^
        --gp-cache outputs/gp_char/gp_char_pred_cache.json ^
        --crf-preds outputs/crf_char/crf_char_pred_spans.json ^
        --min-vote 2 --crf-weight 1.0 --output outputs/gp_char/gp_crf_ensemble.json
"""
import os
import sys
import json
import argparse
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.metrics import NERMetrics

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def eval_vote(samples, gp_preds, crf_preds, min_vote, crf_weight, type_crf, type_k=None):
    type_k = type_k or {}
    m = NERMetrics()
    for bi, sample in enumerate(samples):
        votes = Counter()
        for spans in gp_preds[bi]:
            votes.update(set(tuple(x) for x in spans))
        for span in crf_preds[bi]:
            t = tuple(span)
            w = type_crf.get(t[2], crf_weight)
            if w > 0:
                votes[t] += w
        final = [sp for sp, v in votes.items() if v >= type_k.get(sp[2], min_vote) - 1e-9]
        gold = [tuple(x) for x in sample["entities"]]
        m.update(final, gold)
    return m.get_results()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gp-cache", type=str, required=True)
    parser.add_argument("--crf-preds", type=str, required=True)
    parser.add_argument("--min-vote", type=float, default=2.0)
    parser.add_argument("--crf-weight", type=float, default=1.0)
    parser.add_argument("--type-crf", type=str, default=None,
                        help='逐类型 CRF 权重 JSON，如 {"game": 1.0}；未列类型用 --crf-weight')
    parser.add_argument("--type-k", type=str, default=None,
                        help='逐类型最少票数 JSON，如 {"address": 2.5, "scene": 2.5}')
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    samples = json.load(open(os.path.join(BASE, "data/processed/dev.json"), encoding="utf-8"))
    gp = json.load(open(args.gp_cache, encoding="utf-8"))["preds"]
    crf = json.load(open(args.crf_preds, encoding="utf-8"))["preds"]
    type_crf = json.loads(args.type_crf.replace("'", '"')) if args.type_crf else {}
    type_k = json.loads(args.type_k.replace("'", '"')) if args.type_k else {}
    assert len(samples) == len(gp) == len(crf), (len(samples), len(gp), len(crf))

    res = eval_vote(samples, gp, crf, args.min_vote, args.crf_weight, type_crf, type_k)
    st = res["strict"]
    print(f"跨架构集成(GP×CRF) k={args.min_vote} crf_w={args.crf_weight} type_crf={type_crf or '无'}")
    print(f"  P={st['precision']:.4f} R={st['recall']:.4f} F1={st['f1']:.4f}")
    print("  逐类型 F1: " + " | ".join(f"{t}:{v['f1']:.3f}" for t, v in res["per_type"].items()))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        print("  已保存:", args.output)
    return st["f1"]


if __name__ == "__main__":
    main()
