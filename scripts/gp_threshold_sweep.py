#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GlobalPointer 解码阈值扫描（免训练，一次加载模型测多个阈值）
用法:
  python scripts\\gp_threshold_sweep.py --config config\\config_large_globalpointer.yaml ^
         --checkpoint outputs\\gp_large_seed42\\best_model.pt ^
         --thresholds -2,-1,-0.5,0,0.5,1,2 --output outputs\\gp_threshold_sweep.json
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
import argparse
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="config/config_large_globalpointer.yaml")
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--thresholds", type=str, default="-2,-1,-0.5,0,0.5,1,2")
parser.add_argument("--data", type=str, default=None)
parser.add_argument("--output", type=str, default="outputs/gp_threshold_sweep.json")
args = parser.parse_args()

with open(args.config, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

import torch
from transformers import AutoTokenizer
from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.global_pointer_ner import GlobalPointerNERModel
from src.training.gp_evaluator import evaluate_gp

local_path = config["model"]["local_model_path"]
if os.path.exists(os.path.join(local_path, "vocab.txt")):
    tokenizer = CharTokenizer.from_model_path(local_path)
else:
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["encoder_name"], local_files_only=config["model"].get("local_files_only", True))
data_path = args.data or os.path.join(config["data"]["processed_dir"], "dev.json")
dataset = NERDataset(data_path=data_path, tokenizer=tokenizer,
                     max_seq_length=config["training"]["max_seq_length"])

model = GlobalPointerNERModel(config)
ck = torch.load(args.checkpoint, map_location="cpu")
model.load_state_dict(ck["model_state_dict"])

thresholds = [float(t) for t in args.thresholds.split(",")]
summary = {}
print(f"{'threshold':>10s} {'P':>8s} {'R':>8s} {'F1':>8s}")
for t in thresholds:
    r = evaluate_gp(model, dataset, config, threshold=t)
    s = r["strict"]
    summary[str(t)] = {"precision": s["precision"], "recall": s["recall"], "f1": s["f1"]}
    print(f"{t:>10.2f} {s['precision']:>8.4f} {s['recall']:>8.4f} {s['f1']:>8.4f}")

best_t = max(summary, key=lambda k: summary[k]["f1"])
print(f"\n最优阈值: {best_t} -> F1={summary[best_t]['f1']:.4f}")
with open(args.output, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print("已保存:", args.output)
