# -*- coding: utf-8 -*-
"""OpenConcepts 通道冒烟验证：知识源构建 + 数据集向量 + GP 前向/反向"""
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.knowledge import (
    WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge,
)
from src.model.global_pointer_ner import GlobalPointerNERModel

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = yaml.safe_load(open(os.path.join(BASE, "config/config_large_globalpointer_openconcepts.yaml"), encoding="utf-8"))
mc = cfg["model"]

ks = {}
embed_path = mc.get("word_embed_path")
if os.path.exists(embed_path):
    ks["word_vector"] = WordVectorKnowledge.build_from_train_file(
        "data/processed", embedding_path=embed_path, embedding_dim=mc.get("word_embed_dim", 300))
    print("word_vector: OK")
else:
    print("word_vector: 跳过（文件缺失）")
ks["hownet"] = HowNetKnowledge.build_from_train_file("data/processed", max_sememe_vocab=5000, sememe_dim=64)
ks["gazetteer"] = GazetteerKnowledge.build_from_train_file("data/processed")
ks["geonames"] = GeoNamesKnowledge.build_from_geonames(
    data_dir="data/geonames", knowledge_dim=mc.get("geonames_dim", 128),
    cache_path="data/processed/geonames_cache.json")
ks["openconcepts"] = OpenConceptsKnowledge.build_from_config(
    {"model": mc, "data": cfg["data"]}) if False else OpenConceptsKnowledge.build_from_openconcepts(
    data_dir=mc.get("openconcepts_data_dir", "data/openconcepts"),
    knowledge_dim=mc.get("openconcepts_dim", 128),
    cache_path=mc.get("openconcepts_cache", "data/processed/openconcepts_cache.json"),
    min_score=mc.get("openconcepts_min_score", 0.5))
print("知识源:", sorted(ks), "| OC 实体数:", len(ks["openconcepts"].entity_concepts))

tok = CharTokenizer.from_model_path(mc["local_model_path"])
samples = [{"text": "腾讯公司推出了新款手机游戏原神", "entities": [[0, 1, "company"]]},
           {"text": "彭小军认为，国内银行现在走的是台湾的发卡模式。", "entities": [[0, 2, "name"]]},
           {"text": "浙江省杭州市西湖区文三路138号", "entities": [[0, 2, "address"]]}]
tmp = "data/processed/_oc_smoke.json"
json.dump(samples, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
ds = NERDataset(tmp, tok, max_seq_length=128, knowledge_sources=ks)
batch = ds.collate_fn([ds[0], ds[1], ds[2]])

oc = batch["knowledge_vecs"]["openconcepts"]
print("openconcepts batch shape:", tuple(oc.shape))
for i in range(len(samples)):
    nz = int((oc[i].abs().sum(dim=-1) > 0).sum())
    print(f"  sample{i} 非零位置数: {nz}")

model = GlobalPointerNERModel(cfg).cuda()
n_oc = sum(p.numel() for n, p in model.named_parameters() if "openconcepts" in n)
print("模型 OC 通道参数量:", n_oc)

kwargs = {"input_ids": batch["input_ids"].cuda(), "attention_mask": batch["attention_mask"].cuda(),
          "labels": batch["labels"].cuda(),
          "knowledge_vecs": {k: v.cuda() for k, v in batch["knowledge_vecs"].items()}}
out = model(**kwargs)
print("loss:", round(float(out["loss"]), 4))
out["loss"].backward()
grad_ok = any(p.grad is not None and p.grad.abs().sum() > 0
              for n, p in model.named_parameters() if "openconcepts" in n)
print("OC 通道梯度非零:", grad_ok)
os.remove(tmp)
print("OC_SMOKE_OK" if grad_ok else "OC_SMOKE_FAIL")
