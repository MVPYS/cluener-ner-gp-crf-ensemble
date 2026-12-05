# -*- coding: utf-8 -*-
"""验证增强样本与 dev 的碰撞：旧行为 vs 新行为（硬排除 dev 文本）"""
import json
import sys

sys.path.insert(0, ".")

from src.data.augmentation import build_substitution_samples, build_augmented_samples

train = json.load(open("data/processed/train.json", encoding="utf-8"))
dev_texts = {s["text"] for s in json.load(open("data/processed/dev.json", encoding="utf-8"))}
seen_train = {s["text"] for s in train}

sub = build_substitution_samples([dict(s) for s in train], 5000, seed=42, seen_texts=set(seen_train))
tpl = build_augmented_samples(5000, seed=42, seen_texts=set(seen_train))
print("旧行为(仅排除train): 替换碰撞", sum(1 for s in sub if s["text"] in dev_texts), "/5000 |",
      "模板碰撞", sum(1 for s in tpl if s["text"] in dev_texts), "/5000")

seen_all = seen_train | dev_texts
sub2 = build_substitution_samples([dict(s) for s in train], 5000, seed=42, seen_texts=set(seen_all))
tpl2 = build_augmented_samples(5000, seed=42, seen_texts=set(seen_all))
print("新行为(排除train+dev): 替换碰撞", sum(1 for s in sub2 if s["text"] in dev_texts), "/5000 |",
      "模板碰撞", sum(1 for s in tpl2 if s["text"] in dev_texts), "/5000")
