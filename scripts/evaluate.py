#!/usr/bin/env python
"""评估入口脚本 (CLUENER2020)
用法: python scripts/evaluate.py --checkpoint outputs/best_model.pt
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
    parser = argparse.ArgumentParser(description="知识增强 NER - 评估 (CLUENER2020)")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--output", type=str, default=None, help="保存评估 JSON 结果")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--bilstm", action="store_true",
                        help="按 BiLSTM 模型架构加载 checkpoint")
    parser.add_argument("--no-knowledge", action="store_true", help="禁用知识增强")
    parser.add_argument("--no-postprocess", action="store_true",
                        help="干净评估: 跳过 address/scene 后处理规则，仅统计 CRF 原始输出")
    parser.add_argument("--knowledge-source", type=str, default="word_vector", choices=["word_vector"])
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.download_model:
        config["model"]["local_files_only"] = False
    if args.bilstm:
        config["model"]["bilstm_enabled"] = True
    if args.no_postprocess:
        config.setdefault("training", {})["no_postprocess_eval"] = True

    from transformers import AutoTokenizer
    from src.data.dataset import NERDataset
    from src.model.ner_model import NERModel
    from src.training.evaluator import Evaluator
    from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge
    
    # 构建知识词表 (三通道: 词向量 + HowNet + Gazetteer)
    knowledge = None
    knowledge_sources = None
    if not args.no_knowledge:
        knowledge_sources = {}

        # 词向量通道：文件缺失时跳过（与 train.py 口径一致，避免评估崩溃）
        embed_path = config["model"].get("word_embed_path", "data/models/cc.zh.300.vec")
        wv = None
        if os.path.exists(embed_path):
            wv = WordVectorKnowledge.build_from_train_file(
                config["data"]["processed_dir"],
                embedding_path=embed_path,
                embedding_dim=config["model"].get("word_embed_dim", 300),
            )
            knowledge_sources["word_vector"] = wv
        else:
            logger.warning("词向量文件不存在（%s），跳过该通道，按三通道评估", embed_path)

        hn = HowNetKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
            max_sememe_vocab=config["model"].get("max_sememe_vocab", 5000),
            sememe_dim=config["model"].get("sememe_dim", 64),
        )
        knowledge_sources["hownet"] = hn

        gz = GazetteerKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
        )
        knowledge_sources["gazetteer"] = gz

        geo = GeoNamesKnowledge.build_from_geonames(
            data_dir=config["model"].get("geonames_data_dir", "data/geonames"),
            knowledge_dim=config["model"].get("geonames_dim", 128),
            cache_path=config["model"].get("geonames_cache", "data/processed/geonames_cache.json"),
        )
        knowledge_sources["geonames"] = geo

        if config["model"].get("openconcepts_enabled", True):
            knowledge_sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)

        # 兼容：词向量缺失时回退到 HowNet 作为 knowledge 标记
        knowledge = wv if wv is not None else knowledge_sources.get("hownet")

    # 加载 Tokenizer（逐字级，保证字符位置与 token 位置 1:1 对齐）
    from src.data.char_tokenizer import CharTokenizer
    local_path = config["model"].get("local_model_path", "data/models/bert-base-chinese")
    if os.path.exists(os.path.join(local_path, "vocab.txt")):
        tokenizer = CharTokenizer.from_model_path(local_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["encoder_name"],
            local_files_only=config["model"].get("local_files_only", True),
        )

    # 加载数据集
    data_path = args.data or os.path.join(config["data"]["processed_dir"], "dev.json")
    test_dataset = NERDataset(
        data_path=data_path, tokenizer=tokenizer,
        max_seq_length=config["training"]["max_seq_length"],
        knowledge=knowledge,
        knowledge_sources=knowledge_sources,
    )
    logger.info("测试样本数: %d", len(test_dataset))

    # 加载模型
    model = NERModel(config, knowledge=knowledge)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    logger.info("Checkpoint 已加载: %s", args.checkpoint)

    # 评估
    evaluator = Evaluator(model, config)
    results = evaluator.evaluate(test_dataset, add_missing_scene=True)
    logger.info("评估完成")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logger.info("评估结果已保存: %s", args.output)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import torch
    main()
