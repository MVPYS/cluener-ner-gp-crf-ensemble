"""HowNet 知识服务 — 基于 OpenHowNet (THUNLP)
为每个中文字符构建"义原袋"语义向量（所有义原均值），
与词向量形成互补知识源。
"""
import logging
import os
from typing import List, Dict
import torch

logger = logging.getLogger(__name__)


class HowNetKnowledge:
    """HowNet 知识服务：字符 → 义原袋均值向量 (64维)"""

    def __init__(self, max_sememe_vocab: int = 5000, sememe_dim: int = 64):
        self._hownet = None
        self.max_sememe_vocab = max_sememe_vocab
        self.sememe_dim = sememe_dim

        self.sememe_to_id: Dict[str, int] = {"<PAD>": 0}
        self.sememe_vectors: Dict[int, torch.Tensor] = {0: torch.zeros(sememe_dim)}
        self.char_vectors: Dict[str, torch.Tensor] = {}
        self._built = False

    def _lazy_init(self):
        if self._hownet is None:
            from OpenHowNet import HowNetDict
            self._hownet = HowNetDict()
            logger.info("OpenHowNet 初始化成功")

    def _get_char_sememe_names(self, char: str) -> set:
        """获取单个中文字符的所有义原名称（去重）"""
        self._lazy_init()
        try:
            entries = self._hownet.get_sememes_by_word(char)
            sememes = set()
            for entry in entries:
                for sem in entry["sememes"]:
                    sememes.add(sem.en_zh)
            return sememes
        except Exception as e:
            logger.debug("查询 HowNet 失败 (%s): %s", char, e)
            return set()

    def _get_or_create_sememe_vector(self, sememe_name: str) -> torch.Tensor:
        if sememe_name not in self.sememe_to_id:
            sid = len(self.sememe_to_id)
            if sid < self.max_sememe_vocab:
                self.sememe_to_id[sememe_name] = sid
                vec = torch.randn(self.sememe_dim) * 0.1
                self.sememe_vectors[sid] = vec
                return vec
            else:
                return torch.zeros(self.sememe_dim)
        sid = self.sememe_to_id[sememe_name]
        return self.sememe_vectors.get(sid, torch.zeros(self.sememe_dim))

    def build_vocabulary(self, texts: List[str]):
        """扫描文本，为每个中文字符预计算知识向量（所有义原均值）"""
        self._lazy_init()
        count = 0
        for text in texts:
            for char in text:
                if not ("\u4e00" <= char <= "\u9fff"):
                    continue
                if char in self.char_vectors:
                    continue

                sem_names = self._get_char_sememe_names(char)
                if not sem_names:
                    self.char_vectors[char] = torch.zeros(self.sememe_dim)
                    continue

                vectors = []
                for name in sem_names:
                    v = self._get_or_create_sememe_vector(name)
                    vectors.append(v)

                self.char_vectors[char] = torch.stack(vectors).mean(dim=0)
                count += 1

        self._built = True
        logger.info(
            "HowNet 知识词表: %d 义原, %d 字符已映射",
            len(self.sememe_to_id), len(self.char_vectors),
        )

    def get_knowledge_vectors(self, text: str, max_seq_length: int) -> List[List[float]]:
        """将文本转换为知识向量序列 [max_seq_length, sememe_dim]"""
        vecs = [self.char_vectors.get(char, torch.zeros(self.sememe_dim))
                for char in text]
        result = [torch.zeros(self.sememe_dim)]  # position 0 = [CLS]
        result.extend(vecs[:max_seq_length - 1])
        while len(result) < max_seq_length:
            result.append(torch.zeros(self.sememe_dim))
        return torch.stack(result).tolist()

    def get_vocab_size(self) -> int:
        return self.sememe_dim

    def is_built(self) -> bool:
        return self._built

    @classmethod
    def build_from_train_file(cls, processed_dir: str,
                              max_sememe_vocab: int = 5000,
                              sememe_dim: int = 64) -> "HowNetKnowledge":
        """从训练数据文件构建知识词表"""
        import json
        knowledge = cls(max_sememe_vocab=max_sememe_vocab, sememe_dim=sememe_dim)
        train_path = os.path.join(processed_dir, "train.json")
        if os.path.exists(train_path):
            with open(train_path, "r", encoding="utf-8") as f:
                samples = json.load(f)
            texts = [s["text"] for s in samples if "text" in s]
            knowledge.build_vocabulary(texts)
        else:
            logger.warning("训练数据 %s 不存在，使用空知识词表", train_path)
        return knowledge
