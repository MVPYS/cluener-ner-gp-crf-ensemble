"""快速调试评估脚本（基于 BERT+CRF 的 BIO 序列标注）"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys, json, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
from src.data.dataset import NERDataset
from src.knowledge.gazetteer_client import (
    postprocess_address_entities,
    postprocess_scene_entities,
)
from src.model.ner_model import NERModel
from src.utils.metrics import NERMetrics
from transformers import AutoTokenizer

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--config", type=str, default="config/config.yaml")
ap.add_argument("--checkpoint", type=str, default=None)
ap.add_argument("--no-knowledge", action="store_true", help="禁用知识增强")
ap.add_argument("--knowledge-source", type=str, default="word_vector", choices=["word_vector"])
_args = ap.parse_args()
config_path = _args.config
ckpt_path = _args.checkpoint
no_knowledge = _args.no_knowledge
knowledge_source = _args.knowledge_source

print(f"Config: {config_path}")
print(f"Checkpoint: {ckpt_path}")
print(f"Knowledge: {'Disabled' if no_knowledge else knowledge_source}")

config = yaml.safe_load(open(config_path, "r", encoding="utf-8-sig"))
mc = config.get("model", {})
model_name = mc.get("encoder_name", "bert-base-chinese")
local_path = mc.get("local_model_path", "data/models/bert-base-chinese")
if os.path.exists(os.path.join(local_path, "vocab.txt")):
    model_name = local_path

# 构建知识词表 (多通道)
knowledge = None
knowledge_sources = None
if not no_knowledge:
    from src.knowledge import WordVectorKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge

    knowledge_sources = {}
    knowledge_sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
        embedding_path=mc.get("word_embed_path", "data/models/cc.zh.300.vec"),
        embedding_dim=mc.get("word_embed_dim", 200),
    )
    knowledge_sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=mc.get("geonames_data_dir", "data/geonames"),
        knowledge_dim=mc.get("geonames_dim", 128),
        cache_path=mc.get("geonames_cache", "data/processed/geonames_cache.json"),
    )
    if mc.get("openconcepts_enabled", True):
        knowledge_sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)
    knowledge = knowledge_sources["word_vector"]
    print(f"Knowledge built: word_vector + geonames")

tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
model = NERModel(config, knowledge=knowledge)
if ckpt_path and os.path.exists(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint: {ckpt_path}")
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

dev_path = os.path.join(config["data"]["processed_dir"], "dev.json")
ds = NERDataset(dev_path, tokenizer, knowledge=knowledge, knowledge_sources=knowledge_sources)
print(f"Dev samples: {len(ds)}")

metrics = NERMetrics()
correct, total_pred, total_gold = 0, 0, 0

for idx in range(min(50, len(ds))):
    sample = ds[idx]
    text = sample["text"]
    input_ids = sample["input_ids"].unsqueeze(0).to(device)
    attn = sample["attention_mask"].unsqueeze(0).to(device)
    labels = sample["labels"].unsqueeze(0).to(device)
    seq_len = attn.sum().item()

    with torch.no_grad():
        kwargs = {"input_ids": input_ids, "attention_mask": attn, "labels": labels,
                   "use_knowledge": not no_knowledge}
        if "knowledge_vecs" in sample:
            kv = sample["knowledge_vecs"]
            if isinstance(kv, dict):
                kwargs["knowledge_vecs"] = {
                    k: v.unsqueeze(0).to(device) for k, v in kv.items()
                }
            else:
                kwargs["knowledge_vecs"] = kv.unsqueeze(0).to(device)
        out = model(**kwargs)

    pred_tags = out["predictions"][0].cpu().tolist()
    gold_tags = labels[0].cpu().tolist()[:seq_len]
    pred_tags = pred_tags[:seq_len]

    # 评估 token 级准确率
    for p, g in zip(pred_tags, gold_tags):
        if p == g:
            correct += 1
    total_pred += len(pred_tags)
    total_gold += len(gold_tags)

    # 实体级评估
    pred_entities = NERDataset.bio_to_entities(pred_tags, len(pred_tags))
    geo_knowledge = knowledge_sources.get("geonames") if knowledge_sources else None
    pred_entities = postprocess_address_entities(
        text, pred_entities, NERDataset.ID2ENTITY, geo_knowledge
    )
    pred_entities = postprocess_scene_entities(
        text,
        pred_entities,
        NERDataset.ID2ENTITY,
        geo_knowledge,
        add_missing=geo_knowledge is not None,
    )
    gold_entities = NERDataset.bio_to_entities(gold_tags, len(gold_tags))
    metrics.update(pred_entities, gold_entities)

    if idx < 3:
        print(f"\nSample {idx}: '{text[:50]}...'")
        print(f"  Gold entities: {[(text[s-1:e] if s>0 else text[:e], t) for s, e, t in gold_entities]}")
        print(f"  Pred entities: {[(text[s-1:e] if s>0 else text[:e], t) for s, e, t in pred_entities]}")

token_acc = correct / total_pred if total_pred > 0 else 0
print(f"\n{'='*50}")
print(f"Token 级准确率: {token_acc:.4f} ({correct}/{total_pred})")
print("\n实体级评估 (前 50 条):")
metrics.print_results()
