#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GlobalPointer 训练入口 (CLUENER2020)
用法:
  python scripts\\train_globalpointer.py --config config\\config_large_globalpointer.yaml
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
import random
import argparse
import logging
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="GlobalPointer NER 训练 (CLUENER2020)")
    parser.add_argument("--config", type=str, default="config/config_large_globalpointer.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--accum", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--no-knowledge", action="store_true", help="禁用知识增强")
    parser.add_argument("--augment-multiplier", type=float, default=0.0,
                        help="训练集内存增强倍数（0=关，0.8=额外 80% 合成样本）")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.seed is not None:
        config["training"]["seed"] = args.seed
    if args.output_dir is not None:
        config["training"]["output_dir"] = args.output_dir
        config["training"]["log_dir"] = os.path.join(args.output_dir, "logs")
    if args.batch_size is not None:
        config["training"]["train_batch_size"] = args.batch_size
    if args.accum is not None:
        config["training"]["gradient_accumulation_steps"] = args.accum
    if args.eval_batch_size is not None:
        config["training"]["eval_batch_size"] = args.eval_batch_size
    if args.epochs is not None:
        config["training"]["num_epochs"] = args.epochs

    seed = int(config["training"].get("seed", 42))
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info("随机种子: %d", seed)

    from transformers import AutoTokenizer
    from src.data.char_tokenizer import CharTokenizer
    from src.data.dataset import NERDataset
    from src.model.global_pointer_ner import GlobalPointerNERModel
    from src.training.gp_trainer import GPTrainer

    local_path = config["model"].get("local_model_path", "data/models/chinese-roberta-wwm-ext-large")
    if os.path.exists(os.path.join(local_path, "vocab.txt")):
        tokenizer = CharTokenizer.from_model_path(local_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["encoder_name"], local_files_only=config["model"].get("local_files_only", True))

    # 构建知识词表（四通道，与 CRF 管线一致）
    knowledge_sources = None
    if not args.no_knowledge:
        from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge
        knowledge_sources = {}
        embed_path = config["model"].get("word_embed_path", "data/models/cc.zh.300.vec")
        if os.path.exists(embed_path):
            logger.info("正在构建词向量知识词表...")
            wv = WordVectorKnowledge.build_from_train_file(
                config["data"]["processed_dir"],
                embedding_path=embed_path,
                embedding_dim=config["model"].get("word_embed_dim", 300),
            )
            knowledge_sources["word_vector"] = wv
        logger.info("正在构建 HowNet 义原知识词表...")
        knowledge_sources["hownet"] = HowNetKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
            max_sememe_vocab=config["model"].get("max_sememe_vocab", 5000),
            sememe_dim=config["model"].get("sememe_dim", 64),
        )
        logger.info("正在构建地址地名词典...")
        knowledge_sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
        )
        logger.info("正在加载 GeoNames 地理知识缓存...")
        knowledge_sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
            data_dir=config["model"].get("geonames_data_dir", "data/geonames"),
            knowledge_dim=config["model"].get("geonames_dim", 128),
            cache_path=config["model"].get("geonames_cache", "data/processed/geonames_cache.json"),
        )
        if config["model"].get("openconcepts_enabled", True):
            logger.info("正在加载 OpenConcepts 概念知识缓存...")
            knowledge_sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)
        logger.info("知识增强已启用: %d 个通道生效 %s（配置共 5 槽位；词向量缺失时自动跳过）",
                    len(knowledge_sources), sorted(knowledge_sources))
    else:
        logger.info("知识增强已禁用")

    train_dataset = NERDataset(
        data_path=os.path.join(config["data"]["processed_dir"], "train.json"),
        tokenizer=tokenizer,
        max_seq_length=config["training"]["max_seq_length"],
        knowledge_sources=knowledge_sources,
        augment_multiplier=args.augment_multiplier,
        augment_seed=seed,
    )
    dev_dataset = NERDataset(
        data_path=os.path.join(config["data"]["processed_dir"], "dev.json"),
        tokenizer=tokenizer,
        max_seq_length=config["training"]["max_seq_length"],
        knowledge_sources=knowledge_sources,
    )
    logger.info("训练样本数: %d | 验证样本数: %d", len(train_dataset), len(dev_dataset))

    model = GlobalPointerNERModel(config)
    logger.info("模型参数量: %d", sum(p.numel() for p in model.parameters()))

    trainer = GPTrainer(model, config)
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ck["model_state_dict"])
        trainer.best_f1 = ck.get("best_f1", 0.0)
        trainer.global_step = ck.get("step", 0)
        logger.info("已加载 checkpoint: %s (step=%d, best_f1=%.4f)",
                    args.resume, trainer.global_step, trainer.best_f1)
    trainer.train(train_dataset, eval_dataset=dev_dataset, threshold=args.threshold)


if __name__ == "__main__":
    main()
