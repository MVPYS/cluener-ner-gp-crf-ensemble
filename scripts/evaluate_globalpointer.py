#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GlobalPointer 评估入口 (CLUENER2020)
用法:
  python scripts\\evaluate_globalpointer.py --config config\\config_large_globalpointer.yaml ^
         --checkpoint outputs\\gp_large_seed42\\best_model.pt --output outputs\\gp_result.json
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
import argparse
import logging
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="GlobalPointer NER 评估 (CLUENER2020)")
    parser.add_argument("--config", type=str, default="config/config_large_globalpointer.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=0.0, help="解码阈值，默认 0")
    parser.add_argument("--no-knowledge", action="store_true", help="禁用知识增强")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    import torch
    from transformers import AutoTokenizer
    from src.data.char_tokenizer import CharTokenizer
    from src.data.dataset import NERDataset
    from src.model.global_pointer_ner import GlobalPointerNERModel
    from src.training.gp_evaluator import evaluate_gp

    local_path = config["model"].get("local_model_path", "data/models/chinese-roberta-wwm-ext-large")
    if os.path.exists(os.path.join(local_path, "vocab.txt")):
        tokenizer = CharTokenizer.from_model_path(local_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["encoder_name"], local_files_only=config["model"].get("local_files_only", True))

    # 构建知识词表（与训练口径一致；知识模型评估必须启用）
    knowledge_sources = None
    if not args.no_knowledge:
        from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge
        knowledge_sources = {}
        embed_path = config["model"].get("word_embed_path", "data/models/cc.zh.300.vec")
        if os.path.exists(embed_path):
            knowledge_sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
                config["data"]["processed_dir"],
                embedding_path=embed_path,
                embedding_dim=config["model"].get("word_embed_dim", 300),
            )
        knowledge_sources["hownet"] = HowNetKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
            max_sememe_vocab=config["model"].get("max_sememe_vocab", 5000),
            sememe_dim=config["model"].get("sememe_dim", 64),
        )
        knowledge_sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
        )
        knowledge_sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
            data_dir=config["model"].get("geonames_data_dir", "data/geonames"),
            knowledge_dim=config["model"].get("geonames_dim", 128),
            cache_path=config["model"].get("geonames_cache", "data/processed/geonames_cache.json"),
        )
        if config["model"].get("openconcepts_enabled", True):
            knowledge_sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)

    data_path = args.data or os.path.join(config["data"]["processed_dir"], "dev.json")
    dataset = NERDataset(
        data_path=data_path, tokenizer=tokenizer,
        max_seq_length=config["training"]["max_seq_length"],
        knowledge_sources=knowledge_sources,
    )
    logger.info("测试样本数: %d", len(dataset))

    model = GlobalPointerNERModel(config)
    ck = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ck["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    logger.info("Checkpoint 已加载: %s (step=%d, device=%s)", args.checkpoint, ck.get("step", -1), device)

    results = evaluate_gp(model, dataset, config, threshold=args.threshold)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info("评估结果已保存: %s", args.output)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
