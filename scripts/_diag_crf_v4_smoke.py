# -*- coding: utf-8 -*-
"""CRF v4 输入层注入冒烟测试"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import yaml
import torch

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.ner_model import NERModel
from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge

cfg = yaml.safe_load(open("config/config_large_knowledge_crf_v4.yaml", encoding="utf-8"))
tok = CharTokenizer.from_model_path(cfg["model"]["local_model_path"])

sources = {}
sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
    cfg["data"]["processed_dir"], embedding_path=cfg["model"]["word_embed_path"],
    embedding_dim=cfg["model"]["word_embed_dim"])
sources["hownet"] = HowNetKnowledge.build_from_train_file(
    cfg["data"]["processed_dir"], max_sememe_vocab=cfg["model"]["max_sememe_vocab"],
    sememe_dim=cfg["model"]["sememe_dim"])
sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(cfg["data"]["processed_dir"])
sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
    data_dir=cfg["model"]["geonames_data_dir"], knowledge_dim=cfg["model"]["geonames_dim"],
    cache_path=cfg["model"]["geonames_cache"])

samples = json.load(open("data/processed/dev.json", encoding="utf-8"))[:16]
tmp = "data/processed/_smoke_v4_dev.json"
json.dump(samples, open(tmp, "w", encoding="utf-8"))
ds = NERDataset(data_path=tmp, tokenizer=tok, max_seq_length=128, knowledge_sources=sources)

model = NERModel(cfg, knowledge=sources["word_vector"]).cuda()
print("参数量:", sum(p.numel() for p in model.parameters()))
opt = torch.optim.AdamW([
    {"params": [p for n, p in model.encoder.named_parameters() if p.requires_grad], "lr": 2e-5},
    {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad], "lr": 5e-4},
], lr=2e-5)

losses = []
for step in range(15):
    batch = ds.collate_fn([ds[i] for i in range(4)])
    kv = {k: v.cuda() for k, v in batch["knowledge_vecs"].items()}
    out = model(input_ids=batch["input_ids"].cuda(),
                attention_mask=batch["attention_mask"].cuda(),
                labels=batch["labels"].cuda(),
                knowledge_vecs=kv,
                use_knowledge=True)
    opt.zero_grad()
    out["loss"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    losses.append(round(float(out["loss"]), 3))
print("loss 序列:", losses)

# 无知识路径兼容性
out_nk = model(input_ids=batch["input_ids"].cuda(),
               attention_mask=batch["attention_mask"].cuda(),
               labels=batch["labels"].cuda(),
               use_knowledge=False)
print("无知识路径 loss:", round(float(out_nk["loss"]), 3))
os.remove(tmp)
print("CRF v4 输入层注入冒烟测试通过")
