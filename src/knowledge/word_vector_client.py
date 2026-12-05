"""中文词向量知识服务
基于腾讯 AI Lab 开源词向量 (800万+ 中文词, 200维)
通过 jieba 分词后将词级别语义向量对齐到 BERT token 位置
"""
import logging
import os
from typing import List, Dict, Optional
import torch

logger = logging.getLogger(__name__)


class WordVectorKnowledge:
    """词向量知识服务：词 → 预训练词向量"""

    def __init__(self, embedding_path: str, embedding_dim: int = 200):
        self.embedding_path = embedding_path
        self.embedding_dim = embedding_dim
        # word → 向量
        self.word_vectors: Dict[str, torch.Tensor] = {}
        # 词的总数（用于日志）
        self._total_words = 0
        self._built = False

    def build_vocabulary(self, texts: List[str]):
        """扫描训练文本，加载其中出现的词的词向量"""
        import jieba

        # 1. 分词 + 收集唯一词
        needed_words: set = set()
        for text in texts:
            words = jieba.lcut(text)
            for w in words:
                w = w.strip()
                if w:
                    needed_words.add(w)

        logger.info("词向量: 训练文本含 %d 个唯一词，开始加载...", len(needed_words))

        # 2. 从词向量文件中加载这些词的向量
        if not os.path.exists(self.embedding_path):
            raise FileNotFoundError(
                f"词向量文件未找到: {self.embedding_path}\n"
                "请将词向量文件放入 data/models/ 目录\n"
                "解压后放入 data/models/ 目录"
            )

        loaded = 0
        with open(self.embedding_path, "r", encoding="utf-8") as f:
            # 首行: <词数> <维度>
            header = f.readline()
            parts = header.strip().split()
            if len(parts) == 2:
                self._total_words = int(parts[0])
                file_dim = int(parts[1])
                if file_dim != self.embedding_dim:
                    logger.warning(
                        "词向量文件维度=%d, 配置维度=%d, 以文件为准", file_dim, self.embedding_dim
                    )
                    self.embedding_dim = file_dim

            for line in f:
                line = line.strip()
                if not line:
                    continue
                # 按空格分割: 第一个是词，后面是向量
                parts = line.split(" ")
                word = parts[0]
                if word in needed_words:
                    try:
                        vec = torch.tensor([float(x) for x in parts[1:]])
                        vec = vec / (vec.norm() + 1e-8)  # L2 归一化，消除模长差异
                        self.word_vectors[word] = vec
                        loaded += 1
                    except ValueError:
                        continue

        # 预计算单字背景向量（用于 OOV fallback）
        single_char_vecs = [v for w, v in self.word_vectors.items() if len(w) == 1]
        if single_char_vecs:
            self._bg_vector = torch.stack(single_char_vecs).mean(dim=0)
            logger.info("背景向量: 基于 %d 个单字词向量计算", len(single_char_vecs))
        else:
            self._bg_vector = None

        self._built = True
        logger.info(
            "词向量加载完成: %d/%d 词已映射 (%.1f%%)",
            loaded, len(needed_words),
            loaded / max(len(needed_words), 1) * 100,
        )

    def get_knowledge_vectors(self, text: str, max_seq_length: int) -> List[List[float]]:
        """将文本转换为词向量序列 [max_seq_length, embedding_dim]

        策略: jieba 分词 → 每个字符取所有覆盖词向量的加权平均（权重=词长）
        """
        import jieba

        # jieba 分词，记录每个词的 (start, end, word)
        seg_result = list(jieba.tokenize(text))

        zero_vec = torch.zeros(self.embedding_dim)
        char_vectors = []

        for i, char in enumerate(text):
            # 收集所有覆盖此位置的词及其向量
            covering_vecs = []
            covering_weights = []
            for word, start, end in seg_result:
                if start <= i < end and word in self.word_vectors:
                    w = end - start  # 权重 = 词长（长词更重要）
                    covering_vecs.append(self.word_vectors[word])
                    covering_weights.append(w)

            if covering_vecs:
                # 加权平均：所有覆盖此位置的词的词向量
                weights = torch.tensor(covering_weights, dtype=torch.float)
                weights = weights / weights.sum()  # 归一化权重
                stacked = torch.stack(covering_vecs)
                char_vectors.append((stacked * weights.unsqueeze(1)).sum(dim=0))
            elif char in self.word_vectors:
                # 回退1: 单字词向量
                char_vectors.append(self.word_vectors[char])
            else:
                # 回退2: 子词拆分 — 将未命中词拆为更小子词再查
                sub_words = jieba.lcut_for_search(char)
                sub_vecs = [self.word_vectors[sw] for sw in sub_words if sw in self.word_vectors]
                if sub_vecs:
                    char_vectors.append(torch.stack(sub_vecs).mean(dim=0))
                elif hasattr(self, '_bg_vector'):
                    # 回退3: 单字背景向量
                    char_vectors.append(self._bg_vector)
                else:
                    char_vectors.append(zero_vec)

        # 对齐 BERT token 位置: position 0 = [CLS] 补零
        result = [torch.zeros(self.embedding_dim)]
        result.extend(char_vectors[:max_seq_length - 1])
        while len(result) < max_seq_length:
            result.append(torch.zeros(self.embedding_dim))

        return torch.stack(result).tolist()

    def get_vocab_size(self) -> int:
        return self.embedding_dim

    def is_built(self) -> bool:
        return self._built

    @classmethod
    def build_from_train_file(cls, processed_dir: str, embedding_path: str,
                              embedding_dim: int = 200) -> "WordVectorKnowledge":
        """从训练数据文件构建知识词表（便捷方法）"""
        import json
        knowledge = cls(embedding_path=embedding_path, embedding_dim=embedding_dim)
        train_path = os.path.join(processed_dir, "train.json")
        if os.path.exists(train_path):
            with open(train_path, "r", encoding="utf-8") as f:
                samples = json.load(f)
            texts = [s["text"] for s in samples if "text" in s]
            knowledge.build_vocabulary(texts)
        else:
            logger.warning("训练数据 %s 不存在，使用空知识词表", train_path)
        return knowledge
