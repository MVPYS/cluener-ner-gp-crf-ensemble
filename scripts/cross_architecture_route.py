#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""跨架构逐类型路由集成（P2 定稿实验）

四专家:
  E1 = CRF 无知识 (0.8026)
  E2 = CRF 知识增强 v2 (0.7991)
  E3 = GlobalPointer 4-seed 投票 k=3 (0.8173, 取自预测缓存前 4 个模型)
  E4 = GlobalPointer 知识增强 seed42 (0.8055)
路由: 每类型选用 dev F1 最高的专家，输出整体 strict F1 与路由表。
用法:
  python scripts\\cross_architecture_route.py --output outputs\\route_final.json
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
parser.add_argument("--output", type=str, default="outputs/route_final.json")
parser.add_argument("--gp-cache", type=str, default="outputs/gp_char/gp_char_pred_cache.json")
parser.add_argument("--gp-vote", type=int, default=3, help="GP 集成票数阈值")
parser.add_argument("--gp-n-models", type=int, default=4, help="GP 集成使用的模型数（缓存前 N 个）")
args = parser.parse_args()

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.ner_model import NERModel
from src.model.global_pointer_ner import GlobalPointerNERModel
from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge
from src.utils.metrics import NERMetrics

TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]
DEV = "data/processed/dev.json"


def predict_crf(model, dataset, config, device):
    loader = DataLoader(dataset, batch_size=config["training"].get("eval_batch_size", 8),
                        collate_fn=dataset.collate_fn, num_workers=0)
    out = {}
    with torch.no_grad():
        idx = 0
        for batch in tqdm(loader, desc="CRF 预测"):
            kwargs = {"input_ids": batch["input_ids"].to(device),
                      "attention_mask": batch["attention_mask"].to(device),
                      "labels": batch["labels"].to(device),
                      "use_knowledge": "knowledge_vecs" in batch}
            if "knowledge_vecs" in batch:
                kv = batch["knowledge_vecs"]
                kwargs["knowledge_vecs"] = ({k: v.to(device) for k, v in kv.items()}
                                            if isinstance(kv, dict) else kv.to(device))
            outputs = model(**kwargs)
            for b in range(len(batch["texts"])):
                seq_len = int(batch["attention_mask"][b].sum().item())
                ents = NERDataset.bio_to_entities(outputs["predictions"][b], seq_len)
                out[idx] = [(s - 1, e - 1, t) for s, e, t in ents]
                idx += 1
    return out


def predict_gp(model, dataset, config, device, knowledge=False):
    loader = DataLoader(dataset, batch_size=config["training"].get("eval_batch_size", 8),
                        collate_fn=dataset.collate_fn, num_workers=0)
    out = {}
    with torch.no_grad():
        idx = 0
        for batch in tqdm(loader, desc="GP 预测"):
            kwargs = {"input_ids": batch["input_ids"].to(device),
                      "attention_mask": batch["attention_mask"].to(device)}
            if knowledge and "knowledge_vecs" in batch:
                kv = batch["knowledge_vecs"]
                kwargs["knowledge_vecs"] = ({k: v.to(device) for k, v in kv.items()}
                                            if isinstance(kv, dict) else kv.to(device))
            scores = model(**kwargs)["scores"]
            for b in range(len(batch["texts"])):
                spans = model.decode(scores[b:b + 1], batch["attention_mask"][b], threshold=0.0)
                out[idx] = spans
                idx += 1
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = json.load(open(DEV, encoding="utf-8"))

    clean_cfg = yaml.safe_load(open("config/config_large_clean_crf.yaml", encoding="utf-8"))
    know_cfg = yaml.safe_load(open("config/config_large_knowledge_crf.yaml", encoding="utf-8"))
    gp_cfg = yaml.safe_load(open("config/config_large_globalpointer.yaml", encoding="utf-8"))
    gp_k_cfg = yaml.safe_load(open("config/config_large_globalpointer_knowledge.yaml", encoding="utf-8"))
    tokenizer = CharTokenizer.from_model_path(clean_cfg["model"]["local_model_path"])

    # gold（BIO 重建 == 原始实体标注，已验证一致）
    ds_gold = NERDataset(data_path=DEV, tokenizer=tokenizer,
                         max_seq_length=clean_cfg["training"]["max_seq_length"])
    golds = {}
    for i in range(len(samples)):
        item = ds_gold[i]
        seq_len = int(item["attention_mask"].sum().item())
        ents = NERDataset.bio_to_entities(item["labels"], seq_len)
        golds[i] = [(s - 1, e - 1, t) for s, e, t in ents]

    experts = {}

    # E1: CRF 无知识
    ds1 = NERDataset(data_path=DEV, tokenizer=tokenizer,
                     max_seq_length=clean_cfg["training"]["max_seq_length"])
    m1 = NERModel(clean_cfg, knowledge=None).to(device).eval()
    m1.load_state_dict(torch.load("outputs/crf_char/seed42/best_model.pt", map_location="cpu")["model_state_dict"])
    experts["CRF"] = predict_crf(m1, ds1, clean_cfg, device)
    del m1
    torch.cuda.empty_cache()

    # E2: CRF 知识 v2（知识源与 GP 知识共用，先构建）
    sources = {}
    sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
        know_cfg["data"]["processed_dir"], embedding_path=know_cfg["model"]["word_embed_path"],
        embedding_dim=know_cfg["model"]["word_embed_dim"])
    sources["hownet"] = HowNetKnowledge.build_from_train_file(
        know_cfg["data"]["processed_dir"], max_sememe_vocab=know_cfg["model"]["max_sememe_vocab"],
        sememe_dim=know_cfg["model"]["sememe_dim"])
    sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(know_cfg["data"]["processed_dir"])
    sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=know_cfg["model"]["geonames_data_dir"], knowledge_dim=know_cfg["model"]["geonames_dim"],
        cache_path=know_cfg["model"]["geonames_cache"])
    if know_cfg["model"].get("openconcepts_enabled", True):
        sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(know_cfg)

    ds2 = NERDataset(data_path=DEV, tokenizer=tokenizer,
                     max_seq_length=know_cfg["training"]["max_seq_length"], knowledge_sources=sources)
    m2 = NERModel(know_cfg, knowledge=sources["word_vector"]).to(device).eval()
    m2.load_state_dict(torch.load("outputs/crf_char/seed42_knowledge/best_model.pt", map_location="cpu")["model_state_dict"])
    experts["CRF+K"] = predict_crf(m2, ds2, know_cfg, device)
    del m2
    torch.cuda.empty_cache()

    # E3: GP 4-seed 投票 k=3（从预测缓存取前 4 个模型）
    cache = json.load(open(args.gp_cache, encoding="utf-8"))
    preds = [[[tuple(s) for s in spans] for spans in pm] for pm in cache["preds"]]
    gp_votes = []
    for per_model in preds:
        sample_votes = Counter()
        for spans in per_model[: args.gp_n_models]:
            sample_votes.update(set(spans))
        gp_votes.append({s: c for s, c in sample_votes.items() if c >= args.gp_vote})
    experts["GP-ens"] = {i: list(v.keys()) for i, v in enumerate(gp_votes)}

    # E4: GP 知识增强 seed42
    ds4 = NERDataset(data_path=DEV, tokenizer=tokenizer,
                     max_seq_length=gp_k_cfg["training"]["max_seq_length"], knowledge_sources=sources)
    m4 = GlobalPointerNERModel(gp_k_cfg).to(device).eval()
    m4.load_state_dict(torch.load("outputs/gp_char/seed42_knowledge/best_model.pt", map_location="cpu")["model_state_dict"])
    experts["GP+K"] = predict_gp(m4, ds4, gp_k_cfg, device, knowledge=True)
    del m4
    torch.cuda.empty_cache()

    # 逐类型 F1
    print("\n=== 四专家逐类型 F1 ===")
    header = f"{'type':<14s}" + "".join(f"{e:>10s}" for e in experts)
    print(header)
    per_type = {t: {} for t in TYPES}
    for name, preds in experts.items():
        m = NERMetrics()
        for i in range(len(samples)):
            m.update(preds[i], golds[i])
        r = m.get_results()
        for t in TYPES:
            per_type[t][name] = r["per_type"][t]["f1"]
    for t in TYPES:
        print(f"{t:<14s}" + "".join(f"{per_type[t][e]:>10.4f}" for e in experts))

    # 路由表 + 路由集成
    route = {t: max(experts, key=lambda e: per_type[t][e]) for t in TYPES}
    routed = [set() for _ in range(len(samples))]
    for t in TYPES:
        src = experts[route[t]]
        for i in range(len(samples)):
            for s, e, tt in src[i]:
                if tt == t:
                    routed[i].add((s, e, t))
    m = NERMetrics()
    for i in range(len(samples)):
        m.update(list(routed[i]), golds[i])
    rr = m.get_results()["strict"]

    print("\n=== 路由表 ===")
    for t in TYPES:
        print(f"{t:<14s} -> {route[t]:<8s} (F1={per_type[t][route[t]]:.4f})")
    print(f"\n路由集成 strict F1 = {rr['f1']:.4f} (P={rr['precision']:.4f} R={rr['recall']:.4f})")

    out = {"per_type": per_type, "route": route, "routed": rr,
           "expert_overall": {n: None for n in experts}}
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("已保存:", args.output)


if __name__ == "__main__":
    main()
