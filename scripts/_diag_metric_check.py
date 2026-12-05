# -*- coding: utf-8 -*-
"""将 span 集合与官方评估口径做对比验证

- gold: data/processed/dev.json 的 entities（字符坐标 [start,end] 含端点）
- pred: outputs/gp_char/gp_char_pred_cache.json（4 模型各自的 span 预测），
        另可构造 k 投票集成预测
- 官方口径 A: SeqEntityScore(markup='bio') —— dev 评估口径（位置+类型精确匹配）
- 官方口径 B: 官方 score.py —— test 提交口径（句内按"实体字符串+类型"匹配，宏平均）
- 本项目口径: src/utils/metrics.py::NERMetrics（strict = 位置+类型精确匹配 micro）

输出三者对比表，用于确认 F1 口径是否与官方一致。
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.metrics import NERMetrics
from scripts.official_metric_ref.ner_metrics_official import SeqEntityScore

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ID2ENTITY = {
    1: "address", 2: "book", 3: "company", 4: "game", 5: "government",
    6: "movie", 7: "name", 8: "organization", 9: "position", 10: "scene",
}
ENTITY2ID = {v: k for k, v in ID2ENTITY.items()}
TYPES = sorted(ENTITY2ID)


def spans_to_bio_tags(text_len, spans):
    """span 列表 -> 字符级 BIO 标签序列（与官方 eval 的 tag 序列空间一致；忽略重叠冲突）"""
    tags = ["O"] * text_len
    for s, e, t in sorted(spans, key=lambda x: (x[0], x[1])):
        if s < 0 or e >= text_len or s > e:
            continue
        tags[s] = f"B-{t}"
        for p in range(s + 1, e + 1):
            tags[p] = f"I-{t}"
    return tags


def official_seq_metric(samples, preds):
    scorer = SeqEntityScore(ID2ENTITY, markup="bio")
    for sample, spans in zip(samples, preds):
        words = list(sample["text"])
        gold_tags = spans_to_bio_tags(len(words), [tuple(x) for x in sample["entities"]])
        pred_tags = spans_to_bio_tags(len(words), spans)
        scorer.update(label_paths=[gold_tags], pred_paths=[pred_tags])
    return scorer.result()


def official_score_py(samples, preds):
    """官方 score.py：逐句按类型收集实体字符串集合，TP=字符串同时在预测与金标中"""
    per_type = {t: [0, 0, 0] for t in TYPES}  # tp, fp, fn
    for sample, spans in zip(samples, preds):
        words = list(sample["text"])
        gold = {}
        for s, e, t in sample["entities"]:
            gold.setdefault(t, set()).add("".join(words[s:e + 1]))
        pred = {}
        for s, e, t in spans:
            if s < 0 or e >= len(words) or s > e:
                continue
            pred.setdefault(t, set()).add("".join(words[s:e + 1]))
        for t in TYPES:
            g, p = gold.get(t, set()), pred.get(t, set())
            per_type[t][0] += len(g & p)
            per_type[t][1] += len(p - g)
            per_type[t][2] += len(g - p)
    f1s = []
    for t in TYPES:
        tp, fp, fn = per_type[t]
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s), per_type  # 官方 score.py 输出 10 类宏平均


def ours(samples, preds):
    m = NERMetrics()
    for sample, spans in zip(samples, preds):
        m.update([tuple(x) for x in spans], [tuple(x) for x in sample["entities"]])
    return m.get_results()


def main():
    samples = json.load(open(os.path.join(BASE, "data/processed/dev.json"), encoding="utf-8"))
    cache = json.load(open(os.path.join(BASE, "outputs/gp_char/gp_char_pred_cache.json"), encoding="utf-8"))
    preds_all = cache["preds"]
    n_models = cache["n_models"]
    print(f"dev 样本数: {len(samples)} | 缓存模型数: {n_models}")

    # 1) 单模型 seed42
    single = [set(tuple(x) for x in pm[0]) for pm in preds_all]
    # 2) k=2 投票集成
    ens = []
    for pm in preds_all:
        votes = Counter()
        for spans in pm:
            votes.update(set(tuple(x) for x in spans))
        ens.append([sp for sp, c in votes.items() if c >= 2])

    for name, preds in (("单模型 seed42", single), ("4seed 集成 k=2", ens)):
        off_micro, off_cls = official_seq_metric(samples, preds)
        our = ours(samples, preds)
        off_macro = sum(v["f1"] for v in off_cls.values()) / len(off_cls)
        score_py_macro, _ = official_score_py(samples, preds)
        our_macro = sum(v["f1"] for v in our["per_type"].values()) / len(our["per_type"])
        print(f"\n===== {name} =====")
        print(f"官方 SeqEntityScore(micro): P={off_micro['acc']:.4f} R={off_micro['recall']:.4f} F1={off_micro['f1']:.4f}")
        print(f"本项目 NERMetrics(strict micro): P={our['strict']['precision']:.4f} R={our['strict']['recall']:.4f} F1={our['strict']['f1']:.4f}")
        print(f"官方 Seq 宏平均(mean per-class F1): {off_macro:.4f} | 本项目宏平均: {our_macro:.4f}")
        print(f"官方 score.py(test 字符串匹配, 宏平均): {score_py_macro:.4f}")
        print("逐类型 F1 对比 (官方 seq / 本项目 strict / 差值):")
        for t in TYPES:
            a = off_cls.get(t, {}).get("f1", 0.0)
            b = our["per_type"][t]["f1"]
            print(f"  {t:<13s} {a:.4f} / {b:.4f} / {b - a:+.4f}")


if __name__ == "__main__":
    main()
