#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GlobalPointer 多 checkpoint 投票集成
每个模型独立预测 span（阈值解码），跨模型按 (type, start, end) 投票，
票数 >= min_vote 的 span 保留。支持逐类型投票阈值（--type-k JSON）。
用法:
  python scripts\\gp_ensemble.py --config config\\config_large_globalpointer.yaml ^
         --checkpoints outputs\\gp_large_seed42\\best_model.pt outputs\\gp_large_seed43\\best_model.pt ^
         outputs\\gp_large_seed44\\best_model.pt --output outputs\\gp_ensemble3.json
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
import argparse
import yaml
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="config/config_large_globalpointer.yaml")
parser.add_argument("--checkpoints", nargs="+", required=True)
parser.add_argument("--data", type=str, default=None)
parser.add_argument("--threshold", type=float, default=0.0, help="各模型统一解码阈值")
parser.add_argument("--min-vote", type=int, default=None, help="保留所需最少票数，默认过半数")
parser.add_argument("--type-k", type=str, default=None, help='逐类型最少票数 JSON，如 {"address":2,"scene":2}')
parser.add_argument("--pred-cache", type=str, default=None,
                    help="预测结果缓存 json：存在则跳过模型预测直接投票（用于快速阈值调优）")
parser.add_argument("--with-knowledge", action="store_true",
                    help="构建三/四通道知识词表并在预测时注入（知识模型必须开启）")
parser.add_argument("--output", type=str, default="outputs/gp_ensemble_result.json")
args = parser.parse_args()

with open(args.config, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

import torch
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.global_pointer_ner import GlobalPointerNERModel
from src.utils.metrics import NERMetrics

local_path = config["model"]["local_model_path"]
if os.path.exists(os.path.join(local_path, "vocab.txt")):
    tokenizer = CharTokenizer.from_model_path(local_path)
else:
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["encoder_name"], local_files_only=config["model"].get("local_files_only", True))
data_path = args.data or os.path.join(config["data"]["processed_dir"], "dev.json")

# 知识模型集成：构建知识词表（与 evaluate_globalpointer.py 同口径；词向量缺失时自动降为三通道）
knowledge_sources = None
if args.with_knowledge:
    from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge
    knowledge_sources = {}
    embed_path = config["model"].get("word_embed_path", "data/models/cc.zh.300.vec")
    if os.path.exists(embed_path):
        knowledge_sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
            config["data"]["processed_dir"], embedding_path=embed_path,
            embedding_dim=config["model"].get("word_embed_dim", 300))
    knowledge_sources["hownet"] = HowNetKnowledge.build_from_train_file(
        config["data"]["processed_dir"], max_sememe_vocab=config["model"].get("max_sememe_vocab", 5000),
        sememe_dim=config["model"].get("sememe_dim", 64))
    knowledge_sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(config["data"]["processed_dir"])
    knowledge_sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=config["model"].get("geonames_data_dir", "data/geonames"),
        knowledge_dim=config["model"].get("geonames_dim", 128),
        cache_path=config["model"].get("geonames_cache", "data/processed/geonames_cache.json"))
    if config["model"].get("openconcepts_enabled", True):
        knowledge_sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)
    print("集成评估已启用知识通道:", sorted(knowledge_sources))

dataset = NERDataset(data_path=data_path, tokenizer=tokenizer,
                     max_seq_length=config["training"]["max_seq_length"],
                     knowledge_sources=knowledge_sources)
loader = DataLoader(dataset, batch_size=config["training"].get("eval_batch_size", 8),
                    collate_fn=dataset.collate_fn, num_workers=0)

n_models = len(args.checkpoints)
min_vote = args.min_vote if args.min_vote is not None else (n_models + 1) // 2
type_k = {}
if args.type_k:
    type_k = json.loads(args.type_k)
print(f"模型数: {n_models} | 默认最少票数: {min_vote} | 逐类型: {type_k or '无'}")

# 各模型预测 span（逐模型加载，节省显存；--pred-cache 带模型清单校验，checkpoint 变更自动重建）
all_preds = None
if args.pred_cache and os.path.exists(args.pred_cache):
    with open(args.pred_cache, "r", encoding="utf-8") as f:
        cache = json.load(f)
    if (isinstance(cache, dict)
            and cache.get("n_models") == n_models
            and cache.get("with_knowledge", False) == bool(args.with_knowledge)
            and cache.get("checkpoints") == [os.path.abspath(p) for p in args.checkpoints]):
        # JSON 序列化后 list -> tuple 还原（投票需要可哈希）
        all_preds = [[[tuple(s) for s in spans] for spans in per_model] for per_model in cache["preds"]]
        print(f"预测缓存已加载: {args.pred_cache} ({len(all_preds)} 样本, {n_models} 模型)")
    else:
        print("预测缓存与当前 checkpoint 列表不一致，将重新预测")
if all_preds is None:
    all_preds = [[] for _ in range(len(dataset))]   # 每个样本: [model_idx -> [(s,e,t), ...]]
    for mi, ck_path in enumerate(args.checkpoints):
        model = GlobalPointerNERModel(config)
        ck = torch.load(ck_path, map_location="cpu")
        model.load_state_dict(ck["model_state_dict"])
        model.cuda().eval()
        print(f"[{mi+1}/{n_models}] {ck_path} (step={ck.get('step', -1)})")
        with torch.no_grad():
            sample_idx = 0
            for batch in tqdm(loader, desc=f"预测模型 {mi+1}"):
                kwargs = {
                    "input_ids": batch["input_ids"].cuda(),
                    "attention_mask": batch["attention_mask"].cuda(),
                }
                if "knowledge_vecs" in batch:
                    kv = batch["knowledge_vecs"]
                    kwargs["knowledge_vecs"] = ({k: v.cuda() for k, v in kv.items()}
                                                if isinstance(kv, dict) else kv.cuda())
                scores = model(**kwargs)["scores"]
                for b in range(len(batch["texts"])):
                    spans = model.decode(scores[b:b+1], batch["attention_mask"][b], threshold=args.threshold)
                    all_preds[sample_idx].append(spans)
                    sample_idx += 1
        del model
        torch.cuda.empty_cache()
    if args.pred_cache:
        with open(args.pred_cache, "w", encoding="utf-8") as f:
            json.dump({
                "n_models": n_models,
                "with_knowledge": bool(args.with_knowledge),
                "checkpoints": [os.path.abspath(p) for p in args.checkpoints],
                "preds": all_preds,
            }, f, ensure_ascii=False)
        print(f"预测结果已缓存: {args.pred_cache}")

# 投票
metrics = NERMetrics()
for bi, per_model in enumerate(all_preds):
    sample = dataset.samples[bi]
    votes = Counter()
    for spans in per_model:
        votes.update(set(spans))
    final = []
    for span, cnt in votes.items():
        k = type_k.get(span[2], min_vote)
        if cnt >= k:
            final.append(span)
    text = sample["text"]
    gold = [(s, e, t) for s, e, t in sample["entities"]]
    metrics.update(final, gold)

results = metrics.get_results()
metrics.print_results()
with open(args.output, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("已保存:", args.output)
