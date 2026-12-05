# -*- coding: utf-8 -*-
"""量化 CLUENER2020 嵌套/重叠实体对 BIO 表示的损失"""
import json
import sys

sys.path.insert(0, ".")

import torch
from transformers import AutoTokenizer
from src.data.dataset import NERDataset

tok = AutoTokenizer.from_pretrained("data/models/chinese-roberta-wwm-ext-large", local_files_only=True)

for split in ["train", "dev"]:
    samples = json.load(open(f"data/processed/{split}.json", encoding="utf-8"))
    total_entities = 0
    lost_entities = 0
    samples_with_overlap = 0
    by_type = {}
    for s in samples:
        ents = [(a, b, t) for a, b, t in s["entities"]]
        total_entities += len(ents)
        # 检测重叠（含嵌套）
        overlap = False
        for i in range(len(ents)):
            for j in range(i + 1, len(ents)):
                a1, b1, t1 = ents[i]
                a2, b2, t2 = ents[j]
                if max(a1, a2) <= min(b1, b2):  # 区间相交
                    overlap = True
                    break
            if overlap:
                break
        if overlap:
            samples_with_overlap += 1
        # BIO 重建
        labels = torch.zeros(128, dtype=torch.long)
        for st, en, t in ents:
            eid = NERDataset.ENTITY2ID.get(t, 0)
            if eid == 0:
                continue
            ts, te = st + 1, en + 1
            if te >= 128:
                continue
            labels[ts] = 2 * eid - 1
            for p in range(ts + 1, te + 1):
                labels[p] = 2 * eid
        enc = tok(s["text"], max_length=128, padding="max_length", truncation=True, return_tensors="pt")
        seq = int(enc["attention_mask"].sum())
        bio_gold = {(a - 1, b - 1, t) for a, b, t in NERDataset.bio_to_entities(labels, seq)}
        ent_set = set(ents)
        lost = ent_set - bio_gold
        lost_entities += len(lost)
        for _, _, t in lost:
            by_type[t] = by_type.get(t, 0) + 1
    print(f"[{split}] 样本数={len(samples)} | 实体总数={total_entities} | 含重叠实体样本={samples_with_overlap} "
          f"| BIO 无法表示的实体={lost_entities} ({lost_entities/total_entities:.1%})")
    print("  丢失实体按类型:", by_type)
