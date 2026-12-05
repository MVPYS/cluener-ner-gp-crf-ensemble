#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GlobalPointer 冒烟测试：小样本上前向/反向/解码/评估全链路验证
用法: python scripts\\debug_gp.py [--config config\\config_large_globalpointer.yaml]
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import argparse
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="config/config_large_globalpointer.yaml")
parser.add_argument("--n-samples", type=int, default=16)
args = parser.parse_args()

with open(args.config, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

import torch
from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.global_pointer_ner import GlobalPointerNERModel
from src.training.gp_evaluator import evaluate_gp

torch.manual_seed(0)
local_path = config["model"]["local_model_path"]
tokenizer = CharTokenizer.from_model_path(local_path)

# 用小数据集验证
import json
data_path = os.path.join(config["data"]["processed_dir"], "dev.json")
with open(data_path, "r", encoding="utf-8") as f:
    samples = json.load(f)[: args.n_samples]
tmp_path = os.path.join(os.path.dirname(data_path), "_smoke_dev.json")
with open(tmp_path, "w", encoding="utf-8") as f:
    json.dump(samples, f, ensure_ascii=False)

dataset = NERDataset(data_path=tmp_path, tokenizer=tokenizer, max_seq_length=128)
model = GlobalPointerNERModel(config)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print("参数量:", sum(p.numel() for p in model.parameters()))

# 1) 前向 + 反向
batch = dataset.collate_fn([dataset[i] for i in range(min(4, len(dataset)))])
input_ids = batch["input_ids"].to(device)
attention_mask = batch["attention_mask"].to(device)
labels = batch["labels"].to(device)
model.train()
out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
loss = out["loss"]
print("loss:", float(loss), "scores shape:", tuple(out["scores"].shape))
loss.backward()
print("梯度范数:", sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None))

# 2) 解码示例
model.eval()
with torch.no_grad():
    scores = model(input_ids=input_ids, attention_mask=attention_mask)["scores"]
for b in range(2):
    text = batch["texts"][b]
    preds = model.decode(scores[b : b + 1], attention_mask[b])
    gold = NERDataset.bio_to_entities(labels[b].cpu(), int(attention_mask[b].sum().item()))
    gold = [(s - 1, e - 1, t) for s, e, t in gold]
    print(f"\n[{b}] {text}")
    print("  gold:", [(text[s:e+1], t) for s, e, t in gold])
    print("  pred:", [(text[s:e+1], t) for s, e, t in preds])

# 3) 评估全链路
results = evaluate_gp(model, dataset, config)
print("\nstrict:", results["strict"])

os.remove(tmp_path)
print("\n冒烟测试通过")
