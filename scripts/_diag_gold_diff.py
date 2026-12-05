# -*- coding: utf-8 -*-
"""临时诊断：对比 BIO 标签重建的 gold 与 processed entities gold 的差异"""
import json
import sys

sys.path.insert(0, ".")

import torch
from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset

tok = CharTokenizer.from_model_path("data/models/chinese-roberta-wwm-ext-large")
samples = json.load(open("data/processed/dev.json", encoding="utf-8"))
diff = 0
for si, s in enumerate(samples):
    enc = tok(s["text"], max_length=128, padding="max_length", truncation=True, return_tensors="pt")
    labels = torch.zeros(128, dtype=torch.long)
    for st, en, t in s["entities"]:
        eid = NERDataset.ENTITY2ID.get(t, 0)
        if eid == 0:
            continue
        ts, te = st + 1, en + 1
        if te >= 128:
            continue
        labels[ts] = 2 * eid - 1
        for p in range(ts + 1, te + 1):
            labels[p] = 2 * eid
    seq = int(enc["attention_mask"].sum())
    bio_gold = {(a - 1, b - 1, t) for a, b, t in NERDataset.bio_to_entities(labels, seq)}
    ent_gold = {(a, b, t) for a, b, t in s["entities"]}
    if bio_gold != ent_gold:
        diff += 1
        if diff <= 5:
            print("sample", si, "text:", repr(s["text"][:40]))
            print("  only_entities:", ent_gold - bio_gold)
            print("  only_bio:", bio_gold - ent_gold)
print("不一致样本数:", diff, "/", len(samples))
