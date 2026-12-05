#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按实体可见性分组评估（论文说服力工具）

将 dev 实体分为两组:
  seen   = (实体文本, 类型) 在训练集标注中出现过（记忆组）
  unseen = 未出现过（泛化组）
对每组分别计算 strict micro F1（预测同样按 (文本,类型) 归属分组）。

用法:
  # CRF 模型
  python scripts\\eval_generalization.py --mode crf --config config\\config_large_clean_crf.yaml ^
         --checkpoint outputs\\crf_char\\seed42\\best_model.pt --no-knowledge ^
         --output outputs\\crf_char\\gen_clean.json
  # GP 单模型（默认构建知识源，--no-knowledge 关闭）
  python scripts\\eval_generalization.py --mode gp ^
         --config config\\config_large_globalpointer_knowledge.yaml ^
         --checkpoint outputs\\gp_char\\seed42_knowledge\\best_model.pt ^
         --output outputs\\gp_char\\gen_gp_knowledge.json
  # GP 集成（直接用预测缓存，--gp-cache）
  python scripts\\eval_generalization.py --mode gp-ens ^
         --config config\\config_large_globalpointer.yaml ^
         --gp-cache outputs\\gp_char\\gp_char_pred_cache.json --gp-vote 3 --gp-n-models 4 ^
         --output outputs\\gen_gp_ens.json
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
parser.add_argument("--mode", choices=["crf", "gp", "gp-ens"], required=True)
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--no-knowledge", action="store_true")
parser.add_argument("--gp-cache", type=str, default="outputs/gp_char/gp_char_pred_cache.json")
parser.add_argument("--gp-vote", type=int, default=3)
parser.add_argument("--gp-n-models", type=int, default=4)
parser.add_argument("--output", type=str, required=True)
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

DEV = "data/processed/dev.json"
TRAIN = "data/processed/train.json"


def build_seen_set():
    train = json.load(open(TRAIN, encoding="utf-8"))
    seen = set()
    for s in train:
        for st, en, t in s["entities"]:
            seen.add((s["text"][st:en + 1], t))
    return seen


def main():
    config = yaml.safe_load(open(args.config, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CharTokenizer.from_model_path(config["model"]["local_model_path"])
    dev_samples = json.load(open(DEV, encoding="utf-8"))
    seen_set = build_seen_set()

    # ---------- 预测 ----------
    if args.mode == "gp-ens":
        cache = json.load(open(args.gp_cache, encoding="utf-8"))
        preds_raw = [[[tuple(s) for s in spans] for spans in pm] for pm in cache["preds"]]
        preds = []
        for per_model in preds_raw:
            votes = Counter()
            for spans in per_model[: args.gp_n_models]:
                votes.update(set(spans))
            preds.append([s for s, c in votes.items() if c >= args.gp_vote])
    else:
        # 知识源（需要时构建）
        sources = None
        if not args.no_knowledge:
            sources = {}
            sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
                config["data"]["processed_dir"], embedding_path=config["model"]["word_embed_path"],
                embedding_dim=config["model"]["word_embed_dim"])
            sources["hownet"] = HowNetKnowledge.build_from_train_file(
                config["data"]["processed_dir"], max_sememe_vocab=config["model"]["max_sememe_vocab"],
                sememe_dim=config["model"]["sememe_dim"])
            sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(config["data"]["processed_dir"])
            sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
                data_dir=config["model"]["geonames_data_dir"], knowledge_dim=config["model"]["geonames_dim"],
                cache_path=config["model"]["geonames_cache"])
            if config["model"].get("openconcepts_enabled", True):
                sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)

        ds = NERDataset(data_path=DEV, tokenizer=tokenizer,
                        max_seq_length=config["training"]["max_seq_length"],
                        knowledge_sources=sources)
        loader = DataLoader(ds, batch_size=config["training"].get("eval_batch_size", 8),
                            collate_fn=ds.collate_fn, num_workers=0)

        if args.mode == "crf":
            model = NERModel(config, knowledge=sources["word_vector"] if sources else None).to(device).eval()
        else:
            model = GlobalPointerNERModel(config).to(device).eval()
        ck = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(ck["model_state_dict"])

        preds = []
        with torch.no_grad():
            for batch in tqdm(loader, desc="预测"):
                kwargs = {"input_ids": batch["input_ids"].to(device),
                          "attention_mask": batch["attention_mask"].to(device),
                          "use_knowledge": "knowledge_vecs" in batch}
                if "knowledge_vecs" in batch:
                    kv = batch["knowledge_vecs"]
                    kwargs["knowledge_vecs"] = ({k: v.to(device) for k, v in kv.items()}
                                                if isinstance(kv, dict) else kv.to(device))
                if args.mode == "crf":
                    outputs = model(**kwargs)
                    for b in range(len(batch["texts"])):
                        seq_len = int(batch["attention_mask"][b].sum().item())
                        ents = NERDataset.bio_to_entities(outputs["predictions"][b], seq_len)
                        preds.append([(s - 1, e - 1, t) for s, e, t in ents])
                else:
                    scores = model(input_ids=batch["input_ids"].to(device),
                                   attention_mask=batch["attention_mask"].to(device),
                                   knowledge_vecs=kwargs.get("knowledge_vecs"))["scores"]
                    for b in range(len(batch["texts"])):
                        preds.append(model.decode(scores[b:b + 1], batch["attention_mask"][b], threshold=0.0))

    # ---------- 分组评估 ----------
    gold_groups = {"seen": [], "unseen": []}      # 每样本的 gold 列表
    pred_groups = {"seen": [], "unseen": []}      # 每样本的 pred 列表
    for i, s in enumerate(dev_samples):
        text = s["text"]
        golds = [(st, en, t) for st, en, t in s["entities"]]
        p = preds[i]
        for gname, glist in gold_groups.items():
            glist.append([g for g in golds if ((text[g[0]:g[1] + 1], g[2]) in seen_set) == (gname == "seen")])
        for gname, plist in pred_groups.items():
            plist.append([x for x in p if ((text[x[0]:x[1] + 1], x[2]) in seen_set) == (gname == "seen")])

    out = {}
    for gname in ["seen", "unseen"]:
        m = NERMetrics()
        for i in range(len(dev_samples)):
            m.update(pred_groups[gname][i], gold_groups[gname][i])
        out[gname] = m.get_results()["strict"]
    m_all = NERMetrics()
    for i in range(len(dev_samples)):
        m_all.update(preds[i], [tuple(x) for x in dev_samples[i]["entities"]])
    out["all"] = m_all.get_results()["strict"]

    print(f"\n=== 分组评估 ({args.mode}) ===")
    for gname in ["all", "seen", "unseen"]:
        r = out[gname]
        print(f"{gname:<8s}: P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f}")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("已保存:", args.output)


if __name__ == "__main__":
    main()
