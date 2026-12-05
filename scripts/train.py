#!/usr/bin/env python
"""训练入口脚本 (CLUENER2020)
用法: python scripts/train.py [--config config/config.yaml] [--sample] [--preprocess]
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
import random
import argparse
import logging
import yaml
from collections import Counter
from torch.utils.data import WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="知识增强 NER - 训练 (CLUENER2020)")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="配置文件路径")
    parser.add_argument("--sample", action="store_true", help="使用内置示例数据（10条）")
    parser.add_argument("--preprocess", action="store_true", help="预处理 data/raw/ 中的 CLUENER2020 原始数据")
    parser.add_argument("--download-model", action="store_true", help="强制从 HuggingFace 在线下载模型")
    parser.add_argument("--resume", type=str, default=None, help="断点续训 checkpoint")
    parser.add_argument("--seed", type=int, default=None, help="覆盖 config 中的随机种子")
    parser.add_argument("--output-dir", type=str, default=None, help="覆盖训练输出目录")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖训练 batch size")
    parser.add_argument("--accum", type=int, default=None, help="覆盖梯度累积步数")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="覆盖评估 batch size")
    parser.add_argument("--warmup-steps", type=int, default=None, help="断点恢复时指定原 warmup 步数")
    parser.add_argument("--no-knowledge", action="store_true", help="禁用知识增强（纯 BERT+CRF 基线）")
    parser.add_argument("--no-weak-oversample", action="store_true",
                        help="关闭弱类型过采样；启用内存增强时默认自动关闭")
    parser.add_argument("--bilstm", action="store_true",
                        help="启用 RoBERTa 后的 BiLSTM 特征编码层")
    parser.add_argument("--augment-multiplier", type=float, default=0.0,
                        help="训练集内存增强倍数，0 表示关闭；1.0 表示额外生成与训练集等量样本")
    parser.add_argument("--augment-substitution", action="store_true",
                        help="使用实体替换增强（基于真实训练句），替代默认模板增强")
    parser.add_argument("--knowledge-source", type=str, default="word_vector",
                        choices=["word_vector"], help="知识增强来源（词向量）")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if args.download_model:
        config["model"]["local_files_only"] = False
        logger.info("已设置: 从 HuggingFace 在线下载模型")
    if args.bilstm:
        config["model"]["bilstm_enabled"] = True
        logger.info("已设置: BiLSTM 特征编码层启用")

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
    if args.warmup_steps is not None:
        config["training"]["resume_warmup_steps"] = args.warmup_steps

    seed = int(config["training"].get("seed", 42))
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info("随机种子: %d", seed)

    logger.info("数据集: %s", config["data"]["dataset_name"])

    from transformers import AutoTokenizer
    from src.data.dataset import NERDataset
    from src.data.preprocessing import CLUENER2020Preprocessor
    from src.model.ner_model import NERModel
    from src.training.trainer import Trainer
    
    if args.sample:
        CLUENER2020Preprocessor(
            data_dir=config["data"]["data_dir"],
            processed_dir=config["data"]["processed_dir"],
        ).create_sample_data(config["data"]["processed_dir"])
        logger.info("使用示例数据 (10条)")
    elif args.preprocess:
        preprocessor = CLUENER2020Preprocessor(
            data_dir=config["data"]["data_dir"],
            processed_dir=config["data"]["processed_dir"],
        )
        count = 0
        for split in ["train", "dev", "test"]:
            input_file = os.path.join(config["data"]["data_dir"], f"{split}.json")
            output_file = os.path.join(config["data"]["processed_dir"], f"{split}.json")
            if os.path.exists(input_file):
                preprocessor.process_file(input_file, output_file)
                count += 1
        if count == 0:
            logger.error("未找到 CLUENER2020 数据！请将 train.json/dev.json/test.json 放入 %s",
                         config["data"]["data_dir"])
            logger.error("下载地址: %s", config["data"]["download_url"])
            return
        logger.info("CLUENER2020 数据预处理完成")

    # ---------- 构建知识词表 (双通道: 词向量 + HowNet) ----------
    knowledge = None
    knowledge_sources = None
    if not args.no_knowledge:
        from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge

        knowledge_sources = {}

        # 通道1: fastText 词向量
        embed_path = config["model"].get("word_embed_path", "data/models/cc.zh.300.vec")
        if os.path.exists(embed_path):
            logger.info("正在构建词向量知识词表...")
            wv_knowledge = WordVectorKnowledge.build_from_train_file(
                config["data"]["processed_dir"],
                embedding_path=embed_path,
                embedding_dim=config["model"].get("word_embed_dim", 300),
            )
            knowledge_sources["word_vector"] = wv_knowledge
            logger.info("词向量知识词表构建完成，词表大小: %d", wv_knowledge.get_vocab_size())
        else:
            logger.warning("词向量文件 %s 不存在，跳过", embed_path)

        # 通道2: HowNet 义原
        logger.info("正在构建 HowNet 义原知识词表...")
        hownet_knowledge = HowNetKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
            max_sememe_vocab=config["model"].get("max_sememe_vocab", 5000),
            sememe_dim=config["model"].get("sememe_dim", 64),
        )
        knowledge_sources["hownet"] = hownet_knowledge
        logger.info("HowNet 义原知识词表构建完成，词表大小: %d", hownet_knowledge.get_vocab_size())

        # 通道3: Gazetteer 地址地名词典
        logger.info("正在构建地址地名词典...")
        gz_knowledge = GazetteerKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
        )
        knowledge_sources["gazetteer"] = gz_knowledge
        logger.info("地址地名词典构建完成")

        # 通道4: GeoNames 地理知识图谱
        data_dir = config["model"].get("geonames_data_dir", "data/geonames")
        cache_path = config["model"].get("geonames_cache", "data/processed/geonames_cache.json")
        logger.info("正在构建 GeoNames 地理知识缓存 (自动下载+解析, 首次约 3-5 分钟)...")
        geo_knowledge = GeoNamesKnowledge.build_from_geonames(
            data_dir=data_dir,
            knowledge_dim=config["model"].get("geonames_dim", 128),
            cache_path=cache_path,
        )
        knowledge_sources["geonames"] = geo_knowledge
        logger.info("GeoNames 地理缓存构建完成，实体数: %d", len(geo_knowledge.entity_attrs))

        # 通道5: OpenConcepts 实体概念知识图谱
        if config["model"].get("openconcepts_enabled", True):
            logger.info("正在构建 OpenConcepts 概念知识缓存 (自动下载+解析, 首次约 2-4 分钟)...")
            oc_knowledge = OpenConceptsKnowledge.build_from_config(config)
            knowledge_sources["openconcepts"] = oc_knowledge
            logger.info("OpenConcepts 概念缓存构建完成，实体数: %d", len(oc_knowledge.entity_concepts))

        # 向后兼容: 将第一优先的知识源设为 knowledge
        knowledge = knowledge_sources.get("word_vector") or knowledge_sources.get("hownet")
    else:
        logger.info("知识增强已禁用，使用纯 BERT+CRF 基线")

    # ---------- 加载 Tokenizer（逐字级，保证字符位置与 token 位置 1:1 对齐） ----------
    from src.data.char_tokenizer import CharTokenizer
    local_path = config["model"].get("local_model_path", "data/models/bert-base-chinese")
    if os.path.exists(os.path.join(local_path, "vocab.txt")):
        tokenizer = CharTokenizer.from_model_path(local_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["encoder_name"],
            local_files_only=config["model"].get("local_files_only", True),
        )

    # ---------- 加载数据集 ----------
    # 训练固定使用原始 train.json；dev.json 用于验证
    train_path = os.path.join(config["data"]["processed_dir"], "train.json")
    train_dataset = NERDataset(
        data_path=train_path,
        tokenizer=tokenizer,
        max_seq_length=config["training"]["max_seq_length"],
        knowledge=knowledge,
        knowledge_sources=knowledge_sources,
        augment_multiplier=args.augment_multiplier,
        augment_seed=seed,
        augment_mode="substitution" if args.augment_substitution else "template",
    )
    if args.augment_multiplier > 0:
        logger.info(
            "DataLoader 内存增强启用: multiplier=%.2f, seed=%d",
            args.augment_multiplier,
            seed,
        )
    logger.info(
        "训练数据: %s (原始 %d + 合成 %d = %d 样本)",
        os.path.basename(train_path),
        train_dataset.original_sample_count,
        train_dataset.augmented_sample_count,
        len(train_dataset),
    )

    # 增强模式已经加入 address/scene 合成样本，再开过采样会造成双重偏向。
    use_weak_sampler = (
        not args.no_weak_oversample
        and args.augment_multiplier <= 0
    )
    if use_weak_sampler:
        weak_weights = []
        for sample in train_dataset.samples:
            entity_types = Counter(et for _, _, et in sample.get("entities", []))
            weak_weights.append(
                1.0
                + entity_types.get("address", 0)
                + entity_types.get("scene", 0)
                + entity_types.get("book", 0)
            )
        train_sampler = WeightedRandomSampler(
            weights=weak_weights,
            num_samples=len(weak_weights),
            replacement=True,
        )
        logger.info("弱类型过采样: address/scene 样本权重已启用")
    else:
        train_sampler = None
        logger.info("弱类型过采样: 已关闭")

    dev_dataset = NERDataset(
        data_path=os.path.join(config["data"]["processed_dir"], "dev.json"),
        tokenizer=tokenizer,
        max_seq_length=config["training"]["max_seq_length"],
        knowledge=knowledge,
        knowledge_sources=knowledge_sources,
    )

    logger.info("训练样本数: %d | 验证样本数: %d", len(train_dataset), len(dev_dataset))

    # ---------- 创建模型 ----------
    model = NERModel(config, knowledge=knowledge)
    logger.info("模型参数量: %d", sum(p.numel() for p in model.parameters()))

    # ---------- 训练 ----------
    trainer = Trainer(model, config)
    if args.resume:
        trainer.load_checkpoint(args.resume)
    trainer.train(train_dataset, eval_dataset=dev_dataset, train_sampler=train_sampler)


if __name__ == "__main__":
    main()
