# -*- coding: utf-8 -*-
"""统计 dev 实体在 train 中的可见性（未见实体 = 泛化组）"""
import json

train = json.load(open("data/processed/train.json", encoding="utf-8"))
dev = json.load(open("data/processed/dev.json", encoding="utf-8"))

seen_set = set()          # (entity_text, type) 出现在 train 标注中
train_all_texts = set()
for s in train:
    train_all_texts.add(s["text"])
    for st, en, t in s["entities"]:
        seen_set.add((s["text"][st:en + 1], t))

dev_entities = []
for s in dev:
    for st, en, t in s["entities"]:
        dev_entities.append((s["text"][st:en + 1], t))

seen, unseen = 0, 0
per_type_seen = {}
per_type_total = {}
for text, t in dev_entities:
    per_type_total[t] = per_type_total.get(t, 0) + 1
    if (text, t) in seen_set:
        seen += 1
        per_type_seen[t] = per_type_seen.get(t, 0) + 1
    else:
        unseen += 1

print(f"dev 实体总数: {len(dev_entities)} | 训练标注中见过(同文本+同类型): {seen} | 未见: {unseen} ({unseen/len(dev_entities):.1%})")
print("\n逐类型:")
print(f"{'type':<14s} {'total':>6s} {'seen':>6s} {'unseen':>8s} {'unseen%':>8s}")
for t in sorted(per_type_total):
    s_cnt = per_type_seen.get(t, 0)
    u_cnt = per_type_total[t] - s_cnt
    print(f"{t:<14s} {per_type_total[t]:>6d} {s_cnt:>6d} {u_cnt:>8d} {u_cnt/per_type_total[t]:>7.1%}")

# 顺带统计：dev 整句在 train 中出现过吗（整句泄漏检查）
dev_texts = {s["text"] for s in dev}
dup = dev_texts & train_all_texts
print(f"\ndev 与 train 整句重复数: {len(dup)}")
