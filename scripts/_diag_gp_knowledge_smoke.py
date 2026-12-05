# -*- coding: utf-8 -*-
"""知识增强 GP 冒烟测试：构建知识源 → 前向/反向 → loss 下降 → 门控梯度"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import yaml
import torch

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.global_pointer_ner import GlobalPointerNERModel
from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge

config = yaml.safe_load(open("config/config_large_globalpointer_knowledge.yaml", encoding="utf-8"))
tokenizer = CharTokenizer.from_model_path(config["model"]["local_model_path"])

print("构建知识源...")
sources = {}
sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
    config["data"]["processed_dir"],
    embedding_path=config["model"]["word_embed_path"],
    embedding_dim=config["model"]["word_embed_dim"])
sources["hownet"] = HowNetKnowledge.build_from_train_file(
    config["data"]["processed_dir"],
    max_sememe_vocab=config["model"]["max_sememe_vocab"],
    sememe_dim=config["model"]["sememe_dim"])
sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(config["data"]["processed_dir"])
sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
    data_dir=config["model"]["geonames_data_dir"],
    knowledge_dim=config["model"]["geonames_dim"],
    cache_path=config["model"]["geonames_cache"])
print("知识源构建完成")

# 16 条 dev 子集
samples = json.load(open("data/processed/dev.json", encoding="utf-8"))[:16]
tmp = "data/processed/_smoke_knowledge_dev.json"
json.dump(samples, open(tmp, "w", encoding="utf-8"))
ds = NERDataset(data_path=tmp, tokenizer=tokenizer, max_seq_length=128, knowledge_sources=sources)

model = GlobalPointerNERModel(config).cuda()
print("参数量:", sum(p.numel() for p in model.parameters()))
k_params = [p for n, p in model.named_parameters() if n.startswith("k_")]
print("知识参数数:", len(k_params))

opt = torch.optim.AdamW([
    {"params": [p for n, p in model.encoder.named_parameters() if p.requires_grad], "lr": 2e-5},
    {"params": model.dense.parameters(), "lr": 5e-5},
    {"params": k_params, "lr": 1e-3},
], lr=2e-5)

losses = []
for step in range(20):
    batch = ds.collate_fn([ds[i] for i in range(4)])
    kv = {k: v.cuda() for k, v in batch["knowledge_vecs"].items()}
    out = model(input_ids=batch["input_ids"].cuda(),
                attention_mask=batch["attention_mask"].cuda(),
                labels=batch["labels"].cuda(),
                knowledge_vecs=kv)
    opt.zero_grad()
    out["loss"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    losses.append(round(float(out["loss"]), 3))
print("loss 序列:", losses)

# 知识模块梯度检查
kg = sum(p.grad.norm().item() for p in k_params if p.grad is not None)
print("知识模块梯度范数:", round(kg, 4), "(>0 表示门控在学)")

# 解码示例
model.eval()
with torch.no_grad():
    batch = ds.collate_fn([ds[0]])
    kv = {k: v.cuda() for k, v in batch["knowledge_vecs"].items()}
    scores = model(input_ids=batch["input_ids"].cuda(),
                   attention_mask=batch["attention_mask"].cuda(),
                   knowledge_vecs=kv)["scores"]
text = batch["texts"][0]
preds = model.decode(scores[0:1], batch["attention_mask"][0])
print("样本:", text[:40])
print("预测:", [(text[s:e+1], t) for s, e, t in preds])
os.remove(tmp)
print("知识增强 GP 冒烟测试通过")
