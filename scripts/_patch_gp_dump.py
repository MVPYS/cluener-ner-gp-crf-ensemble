# -*- coding: utf-8 -*-
"""修正 score_dump_gp.py：适配 _scores 返回 [B, C, L, L] 与 NERDataset 签名"""
import os

p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "score_dump_gp.py")
t = open(p, encoding="utf-8").read()

pairs = [
    ('ds = NERDataset(os.path.join(ROOT, "data/processed/dev.json"), tokenizer,\n                    max_seq_length=max_len, is_train=False)',
     'ds = NERDataset(os.path.join(ROOT, "data/processed/dev.json"), tokenizer,\n                    max_seq_length=max_len)'),
    ('        with torch.no_grad():\n            scores = model._scores(ids, mask, kv)   # [B, L, L, C]\n        scores = scores.float().cpu()',
     '        with torch.no_grad():\n            scores = model._scores(ids, mask, kv)[0]   # [B, C, L, L]\n        scores = scores.float().cpu()'),
    ('            for c, tname in enumerate(ENTITY_TYPES):\n                sc = scores[b, :, :, c]',
     '            valid_len = int(mask[b].sum().item())\n            for c, tname in enumerate(ENTITY_TYPES):\n                sc = scores[b, c]'),
    ('                idx = (sc > args.floor).nonzero(as_tuple=False)',
     '                idx = (sc > args.floor).nonzero(as_tuple=False)\n                idx = idx[(idx[:, 0] >= 1) & (idx[:, 1] < valid_len)]'),
    ('        "n_samples": len(out),',
     '        "entity_types": ENTITY_TYPES,\n        "n_samples": len(out),'),
]

missing = []
for old, new in pairs:
    if old not in t:
        missing.append(old[:60])
    t = t.replace(old, new)
open(p, "w", encoding="utf-8").write(t)
print("patched; missing patterns:", missing)
