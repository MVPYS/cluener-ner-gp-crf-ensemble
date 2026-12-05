#!/usr/bin/env python
"""高 F1 平均模型 + Best Model 集成评估
策略: 投票法 — 两个模型都预测到的实体保留，仅单一模型预测的高置信度(>0.7)也保留
用法: python scripts/ensemble_eval.py --swa outputs/ema_model.pt --best outputs/best_model.pt
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys, json, argparse, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

import yaml, torch
from tqdm import tqdm

from transformers import AutoTokenizer
from src.data.dataset import NERDataset
from src.knowledge.gazetteer_client import (
    postprocess_address_entities,
    postprocess_scene_entities,
)
from src.model.ner_model import NERModel
from src.utils.metrics import NERMetrics


def load_model(config, checkpoint_path, knowledge):
    model = NERModel(config, knowledge=knowledge)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model


def predict_entities(model, tokenizer, text, knowledge, device, max_len=128):
    """返回 {(start, end, type)} 实体集合"""
    encoding = tokenizer(text, max_length=max_len, padding="max_length",
                         truncation=True, return_tensors="pt")
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "use_knowledge": True}
    if knowledge is not None and knowledge.is_built():
        k_vecs = knowledge.get_knowledge_vectors(text, max_len)
        kwargs["knowledge_vecs"] = torch.tensor([k_vecs], dtype=torch.float).to(device)

    with torch.no_grad():
        outputs = model(**kwargs)

    preds = outputs["predictions"][0]
    seq_len = attention_mask.sum().item()
    entities = NERDataset.bio_to_entities(preds.cpu(), seq_len)
    entities = postprocess_address_entities(text, entities, NERDataset.ID2ENTITY)
    entities = postprocess_scene_entities(text, entities, NERDataset.ID2ENTITY)
    return {(s, e, t) for s, e, t in entities if t != "O"}


def predict_entities_with_sources(model, tokenizer, text, knowledge_sources, device, max_len=128):
    """返回实体集合，支持多知识源 dict"""
    encoding = tokenizer(text, max_length=max_len, padding="max_length",
                         truncation=True, return_tensors="pt")
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "use_knowledge": True}

    # Build knowledge_vecs dict from all sources
    kv_dict = {}
    for src_name, src in knowledge_sources.items():
        if src.is_built():
            k_vecs = src.get_knowledge_vectors(text, max_len)
            kv_dict[src_name] = torch.tensor([k_vecs], dtype=torch.float).to(device)
    kwargs["knowledge_vecs"] = kv_dict

    with torch.no_grad():
        outputs = model(**kwargs)

    preds = outputs["predictions"][0]
    seq_len = attention_mask.sum().item()
    entities = NERDataset.bio_to_entities(preds.cpu(), seq_len)
    geo_knowledge = knowledge_sources.get("geonames") if knowledge_sources else None
    entities = postprocess_address_entities(
        text, entities, NERDataset.ID2ENTITY, geo_knowledge
    )
    entities = postprocess_scene_entities(
        text, entities, NERDataset.ID2ENTITY, geo_knowledge,
        add_missing=geo_knowledge is not None,
    )
    return {(s, e, t) for s, e, t in entities if t != "O"}


def ensemble_predict(swa_entities, best_entities):
    """Intersection策略: 只保留两个模型共识的实体
    - 两个模型都预测到 (相同 span + type) → 保留
    - 仅单一模型预测到 → 丢弃 (减少假阳性)
    策略: INTERSECTION，高精度
    """
    return swa_entities & best_entities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--swa", type=str, default="outputs/ema_model.pt")
    parser.add_argument("--best", type=str, default="outputs/best_model.pt")
    parser.add_argument("--data", type=str, default=None, help="评估数据 (默认 dev)")
    args = parser.parse_args()

    config = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    mc = config.get("model", {})

    # 构建知识 (三通道)
    from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge
    knowledge_sources = {}
    wv = WordVectorKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
        embedding_path=mc.get("word_embed_path", "data/models/cc.zh.300.vec"),
        embedding_dim=mc.get("word_embed_dim", 300),
    )
    knowledge_sources["word_vector"] = wv
    hn = HowNetKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
        max_sememe_vocab=mc.get("max_sememe_vocab", 5000),
        sememe_dim=mc.get("sememe_dim", 64),
    )
    knowledge_sources["hownet"] = hn
    gz = GazetteerKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
    )
    knowledge_sources["gazetteer"] = gz
    knowledge_sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=mc.get("geonames_data_dir", "data/geonames"),
        knowledge_dim=mc.get("geonames_dim", 128),
        cache_path=mc.get("geonames_cache", "data/processed/geonames_cache.json"),
    )
    if mc.get("openconcepts_enabled", True):
        knowledge_sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)
    knowledge = wv

    # Tokenizer
    local_path = mc.get("local_model_path", "data/models/chinese-roberta-wwm-ext")
    tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=True)

    # 加载两个模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading EMA model...")
    ema_model = load_model(config, args.swa, knowledge).to(device)
    logger.info("Loading Best model...")
    best_model = load_model(config, args.best, knowledge).to(device)

    # 加载数据
    data_path = args.data or os.path.join(config["data"]["processed_dir"], "dev.json")
    with open(data_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    # 评估
    swa_metrics = NERMetrics()
    best_metrics = NERMetrics()
    ensemble_metrics = NERMetrics()

    for sample in tqdm(samples, desc="Evaluating"):
        text = sample["text"]
        # 将字符级 gold 转为 token 级 (与 bio_to_entities 输出对齐: +1 跳 [CLS])
        gold_entities = set()
        max_len = config["training"].get("max_seq_length", 128)
        for s, e, t in sample.get("entities", []):
            tok_s, tok_e = s + 1, e + 1
            if tok_e < max_len:
                gold_entities.add((tok_s, tok_e, t))
        swa_ents = predict_entities_with_sources(ema_model, tokenizer, text, knowledge_sources, device)
        best_ents = predict_entities_with_sources(best_model, tokenizer, text, knowledge_sources, device)
        ensemble_ents = ensemble_predict(swa_ents, best_ents)

        swa_metrics.update(swa_ents, gold_entities)
        best_metrics.update(best_ents, gold_entities)
        ensemble_metrics.update(ensemble_ents, gold_entities)

    logger.info("=" * 60)
    logger.info("EMA Model:")
    swa_results = swa_metrics.get_results()
    logger.info("  Strict F1: %.4f", swa_results["strict"]["f1"])
    logger.info("  Relaxed F1: %.4f", swa_results["relaxed"]["f1"])

    logger.info("Best Model:")
    best_results = best_metrics.get_results()
    logger.info("  Strict F1: %.4f", best_results["strict"]["f1"])
    logger.info("  Relaxed F1: %.4f", best_results["relaxed"]["f1"])

    logger.info("Ensemble (Intersection):")
    ens_results = ensemble_metrics.get_results()
    logger.info("  Strict F1: %.4f", ens_results["strict"]["f1"])
    logger.info("  Relaxed F1: %.4f", ens_results["relaxed"]["f1"])

    # Per-type comparison
    logger.info("\nPer-type Strict F1:")
    logger.info(f"{'Type':15s} {'EMA':>8s} {'Best':>8s} {'Ensemble':>8s} {'Delta':>8s}")
    logger.info("-" * 51)
    for etype in sorted(swa_results["per_type"].keys()):
        s = swa_results["per_type"][etype]["f1"]
        b = best_results["per_type"][etype]["f1"]
        e = ens_results["per_type"][etype]["f1"]
        d = e - max(s, b)
        logger.info(f"{etype:15s} {s:8.4f} {b:8.4f} {e:8.4f} {d:+8.4f}")

    # 保存结果
    out = {
        "swa": swa_results,
        "best": best_results,
        "ensemble": ens_results
    }
    out_path = os.path.join(os.path.dirname(args.swa), "ensemble_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    main()
