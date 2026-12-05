#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CRF 无知识 vs 有知识：逐类型对比 + 路由集成评估

路由 = 每个类型选用 dev 上 F1 更高的那个模型（知识选择性路由）。
用法:
  python scripts\\crf_knowledge_route.py --output outputs\\crf_char\\crf_route_result.json
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
import argparse
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--clean-config", type=str, default="config/config_large_clean_crf.yaml")
parser.add_argument("--knowledge-config", type=str, default="config/config_large_knowledge_crf.yaml")
parser.add_argument("--clean-checkpoint", type=str, default="outputs/crf_char/seed42/best_model.pt")
parser.add_argument("--knowledge-checkpoint", type=str, default="outputs/crf_char/seed42_knowledge/best_model.pt")
parser.add_argument("--output", type=str, default="outputs/crf_char/crf_route_result.json")
args = parser.parse_args()

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.ner_model import NERModel
from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge
from src.utils.metrics import NERMetrics


def predict_all(model, dataset, config, device):
    """返回 {样本索引: [(start,end,type) 字符坐标 set]}"""
    loader = DataLoader(dataset, batch_size=config["training"].get("eval_batch_size", 8),
                        collate_fn=dataset.collate_fn, num_workers=0)
    results = {}
    with torch.no_grad():
        sample_idx = 0
        for batch in tqdm(loader, desc="预测"):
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
                results[sample_idx] = [(s - 1, e - 1, t) for s, e, t in ents]
                sample_idx += 1
    return results


def main():
    clean_cfg = yaml.safe_load(open(args.clean_config, encoding="utf-8"))
    know_cfg = yaml.safe_load(open(args.knowledge_config, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CharTokenizer.from_model_path(clean_cfg["model"]["local_model_path"])

    dev_path = os.path.join(clean_cfg["data"]["processed_dir"], "dev.json")
    samples = json.load(open(dev_path, encoding="utf-8"))

    # 知识源（仅知识模型需要）
    sources = {}
    sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
        know_cfg["data"]["processed_dir"],
        embedding_path=know_cfg["model"]["word_embed_path"],
        embedding_dim=know_cfg["model"]["word_embed_dim"])
    sources["hownet"] = HowNetKnowledge.build_from_train_file(
        know_cfg["data"]["processed_dir"],
        max_sememe_vocab=know_cfg["model"]["max_sememe_vocab"],
        sememe_dim=know_cfg["model"]["sememe_dim"])
    sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(know_cfg["data"]["processed_dir"])
    sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=know_cfg["model"]["geonames_data_dir"],
        knowledge_dim=know_cfg["model"]["geonames_dim"],
        cache_path=know_cfg["model"]["geonames_cache"])
    if know_cfg["model"].get("openconcepts_enabled", True):
        sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(know_cfg)

    # 无知识模型
    ds_clean = NERDataset(data_path=dev_path, tokenizer=tokenizer,
                          max_seq_length=clean_cfg["training"]["max_seq_length"])
    model_a = NERModel(clean_cfg, knowledge=None).to(device).eval()
    model_a.load_state_dict(torch.load(args.clean_checkpoint, map_location="cpu")["model_state_dict"])
    preds_a = predict_all(model_a, ds_clean, clean_cfg, device)
    del model_a
    torch.cuda.empty_cache()

    # 知识模型
    ds_know = NERDataset(data_path=dev_path, tokenizer=tokenizer,
                         max_seq_length=know_cfg["training"]["max_seq_length"],
                         knowledge_sources=sources)
    model_b = NERModel(know_cfg, knowledge=sources["word_vector"]).to(device).eval()
    model_b.load_state_dict(torch.load(args.knowledge_checkpoint, map_location="cpu")["model_state_dict"])
    preds_b = predict_all(model_b, ds_know, know_cfg, device)
    del model_b
    torch.cuda.empty_cache()

    # gold（BIO 口径，与 evaluate.py 一致）
    ds_gold = NERDataset(data_path=dev_path, tokenizer=tokenizer,
                         max_seq_length=clean_cfg["training"]["max_seq_length"])
    golds = {}
    for i, s in enumerate(samples):
        item = ds_gold[i]
        seq_len = int(item["attention_mask"].sum().item())
        ents = NERDataset.bio_to_entities(item["labels"], seq_len)
        golds[i] = [(st - 1, en - 1, t) for st, en, t in ents]

    # 逐类型 F1
    def per_type(preds):
        m = NERMetrics()
        for i in range(len(samples)):
            m.update(preds[i], golds[i])
        return m.get_results()

    r_a = per_type(preds_a)
    r_b = per_type(preds_b)

    print("\n逐类型对比 (无知识 A vs 有知识 B):")
    print(f"{'type':<14s} {'A':>8s} {'B':>8s} {'B-A':>8s} {'路由选择':>6s}")
    route = {}
    for t in ["address", "book", "company", "game", "government",
              "movie", "name", "organization", "position", "scene"]:
        fa, fb = r_a["per_type"][t]["f1"], r_b["per_type"][t]["f1"]
        route[t] = "B" if fb > fa else "A"
        print(f"{t:<14s} {fa:>8.4f} {fb:>8.4f} {fb-fa:>+8.4f} {route[t]:>6s}")

    # 路由集成
    routed = []
    for i in range(len(samples)):
        spans = set()
        for t, choice in route.items():
            src = preds_b if choice == "B" else preds_a
            for s, e, tt in src[i]:
                if tt == t:
                    spans.add((s, e, t))
        routed.append(list(spans))
    m = NERMetrics()
    for i in range(len(samples)):
        m.update(routed[i], golds[i])
    rr = m.get_results()["strict"]

    print("\n=== 结果汇总 ===")
    print(f"无知识 CRF:        F1={r_a['strict']['f1']:.4f}")
    print(f"有知识 CRF:        F1={r_b['strict']['f1']:.4f}")
    print(f"逐类型路由集成:    F1={rr['f1']:.4f} (P={rr['precision']:.4f} R={rr['recall']:.4f})")

    out = {
        "clean": r_a["strict"],
        "knowledge": r_b["strict"],
        "routed": rr,
        "route": route,
        "per_type_clean": r_a["per_type"],
        "per_type_knowledge": r_b["per_type"],
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("已保存:", args.output)


if __name__ == "__main__":
    main()
