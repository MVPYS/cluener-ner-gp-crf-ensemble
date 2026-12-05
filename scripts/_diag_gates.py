# -*- coding: utf-8 -*-
"""诊断 v2 知识 CRF 的逐类型门控收敛值"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import torch

from src.model.ner_model import NERModel
from src.data.dataset import NERDataset

cfg = yaml.safe_load(open("config/config_large_knowledge_crf.yaml", encoding="utf-8"))
model = NERModel(cfg, knowledge=None)
ck = torch.load("outputs/crf_char/seed42_knowledge/best_model.pt", map_location="cpu")
model.load_state_dict(ck["model_state_dict"])

print("checkpoint step:", ck.get("step"), "best_f1:", ck.get("best_f1"))
for gate_name in ["word_gate", "hownet_gate", "gazetteer_word_gate"]:
    g = torch.tanh(getattr(model, gate_name)).detach()
    print(f"\n{gate_name} (tanh 后, 按类型):")
    for eid, name in sorted(NERDataset.ID2ENTITY.items()):
        b_tag, i_tag = 2 * eid - 1, 2 * eid
        print(f"  {name:<14s} B={g[b_tag]:+.3f} I={g[i_tag]:+.3f}")
