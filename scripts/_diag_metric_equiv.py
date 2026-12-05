# -*- coding: utf-8 -*-
"""口径等价性受控实验
1) 用"非重叠预测"验证：官方 SeqEntityScore(BIO) 与本项目 NERMetrics(strict) 是否完全等价；
2) 统计 GP 预测中重叠/嵌套实体的比例，解释真实数据上的微小差异来源。
"""
import json
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.metrics import NERMetrics
from scripts.official_metric_ref.ner_metrics_official import SeqEntityScore
from scripts._diag_metric_check import spans_to_bio_tags, ID2ENTITY, TYPES

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ours(samples, preds):
    m = NERMetrics()
    for sample, spans in zip(samples, preds):
        m.update([tuple(x) for x in spans], [tuple(x) for x in sample["entities"]])
    return m.get_results()["strict"]


def official(samples, preds):
    scorer = SeqEntityScore(ID2ENTITY, markup="bio")
    for sample, spans in zip(samples, preds):
        n = len(sample["text"])
        scorer.update(
            label_paths=[spans_to_bio_tags(n, [tuple(x) for x in sample["entities"]])],
            pred_paths=[spans_to_bio_tags(n, spans)],
        )
    return scorer.result()[0]


def non_overlapping(spans):
    """按 start 排序后丢弃与已保留区间重叠的 span（保证可无损转为 BIO）"""
    kept = []
    for s, e, t in sorted(spans, key=lambda x: (x[0], x[1])):
        if any(not (e < a or s > b) for a, b, _ in kept):
            continue
        kept.append((s, e, t))
    return kept


def main():
    samples = json.load(open(os.path.join(BASE, "data/processed/dev.json"), encoding="utf-8"))
    cache = json.load(open(os.path.join(BASE, "outputs/gp_char/gp_char_pred_cache.json"), encoding="utf-8"))
    preds_all = cache["preds"]

    # ---- 1) 受控实验：非重叠预测下两套口径是否完全一致 ----
    rng = random.Random(0)
    controlled_preds = []
    for sample in samples:
        gold = non_overlapping([tuple(x) for x in sample["entities"]])
        pred = []
        for s, e, t in gold:
            r = rng.random()
            if r < 0.15:      # 15% 漏报
                continue
            if r > 0.90:      # 10% 边界错一位（错报+漏报）
                pred.append((max(0, s - 1), e, t))
                continue
            pred.append((s, e, t))
        controlled_preds.append(non_overlapping(pred))
    a = ours(samples, controlled_preds)
    b = official(samples, controlled_preds)
    print("【受控实验：非重叠预测】")
    print(f"  本项目 strict : P={a['precision']:.6f} R={a['recall']:.6f} F1={a['f1']:.6f}")
    print(f"  官方 seq(BIO) : P={b['acc']:.6f} R={b['recall']:.6f} F1={b['f1']:.6f}")
    print(f"  差值: dP={a['precision']-b['acc']:+.6f} dR={a['recall']-b['recall']:+.6f} dF1={a['f1']-b['f1']:+.6f}")

    # ---- 2) 真实 GP 预测中的重叠比例 ----
    print("\n【GP 预测中的重叠/嵌套实体统计】")
    total_pred, overlap_pred, samples_with_overlap = 0, 0, 0
    for pm in preds_all:
        for spans in pm:
            spans = [tuple(x) for x in spans]
            total_pred += len(spans)
            hit = False
            for i in range(len(spans)):
                for j in range(i + 1, len(spans)):
                    s1, e1, _ = spans[i]
                    s2, e2, _ = spans[j]
                    if not (e1 < s2 or s1 > e2):
                        overlap_pred += 1
                        hit = True
                        break
                if hit:
                    break
            samples_with_overlap += int(hit)
    print(f"  预测实体总数: {total_pred} | 参与重叠的实体数: {overlap_pred} "
          f"({overlap_pred / max(total_pred,1):.2%}) | 含重叠的样本-模型组合: {samples_with_overlap}")


if __name__ == "__main__":
    main()
