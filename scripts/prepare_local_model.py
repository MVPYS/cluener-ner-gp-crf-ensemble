#!/usr/bin/env python
"""
准备本地 BERT 模型（无需联网下载）
从 HuggingFace 缓存中读取 config 和 vocab，生成随机初始化的模型权重
"""
import os
import sys
import json
import logging
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# 已知的缓存路径
CACHE_DIR = os.path.expanduser(r"~\.cache\huggingface\hub\models--bert-base-chinese")
LOCAL_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "models", "bert-base-chinese")


def find_snapshot_dir():
    """在 HuggingFace 缓存中找到快照目录"""
    snapshots_dir = os.path.join(CACHE_DIR, "snapshots")
    if os.path.exists(snapshots_dir):
        snapshots = os.listdir(snapshots_dir)
        if snapshots:
            return os.path.join(snapshots_dir, snapshots[0])
    return None


def find_cached_config():
    """查找缓存中的 config.json"""
    # 从 .no_exist 目录查找（新版本缓存）
    no_exist_dir = os.path.join(CACHE_DIR, ".no_exist")
    for root, dirs, files in os.walk(CACHE_DIR):
        for f in files:
            if f == "config.json":
                return os.path.join(root, f)
    return None


def prepare_model():
    """准备本地 BERT 模型"""
    os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)

    # 查找缓存的 config.json
    config_path = find_cached_config()
    vocab_path = None
    tokenizer_path = None

    if config_path:
        snapshot_dir = os.path.dirname(config_path)
        vocab_path = os.path.join(snapshot_dir, "vocab.txt")
        tokenizer_path = os.path.join(snapshot_dir, "tokenizer.json")
        tokenizer_config_path = os.path.join(snapshot_dir, "tokenizer_config.json")
        logger.info(f"找到缓存快照: {snapshot_dir}")

        # 复制 config
        shutil.copy2(config_path, os.path.join(LOCAL_MODEL_DIR, "config.json"))
        logger.info(f"config.json 已复制")

        # 复制 vocab
        if os.path.exists(vocab_path):
            shutil.copy2(vocab_path, os.path.join(LOCAL_MODEL_DIR, "vocab.txt"))
            logger.info(f"vocab.txt 已复制 ({os.path.getsize(vocab_path)} bytes)")

        # 复制 tokenizer
        if os.path.exists(tokenizer_path):
            shutil.copy2(tokenizer_path, os.path.join(LOCAL_MODEL_DIR, "tokenizer.json"))
        if os.path.exists(tokenizer_config_path):
            shutil.copy2(tokenizer_config_path, os.path.join(LOCAL_MODEL_DIR, "tokenizer_config.json"))
    else:
        logger.error(f"未找到 bert-base-chinese 缓存！请先运行: python -c \"from transformers import AutoModel; AutoModel.from_pretrained('bert-base-chinese')\"")
        return False

    # 创建随机初始化的模型权重
    logger.info("正在创建随机初始化的 BERT 模型权重...")
    from transformers import BertConfig, AutoModel

    config = BertConfig.from_pretrained(LOCAL_MODEL_DIR)
    model = AutoModel(config)

    # 保存模型权重
    model_path = os.path.join(LOCAL_MODEL_DIR, "pytorch_model.bin")
    model.save_pretrained(LOCAL_MODEL_DIR)
    logger.info(f"模型权重已保存: {model_path} ({sum(p.numel() for p in model.parameters()):,} 参数)")

    logger.info(f"本地模型就绪: {LOCAL_MODEL_DIR}")
    return True


if __name__ == "__main__":
    success = prepare_model()
    if success:
        print(f"\n✅ 本地模型已准备好！")
        print(f"   路径: {LOCAL_MODEL_DIR}")
        print(f"   现在可以运行: python scripts/train.py --preprocess")
    else:
        print(f"\n❌ 准备失败")
