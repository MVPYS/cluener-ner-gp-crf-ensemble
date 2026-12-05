"""NER 数据集（BIO 序列标注格式）
BERT 编码 → BIO 标签序列 → CRF 训练/解码
支持 词向量知识增强特征
"""
import json
import os
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class NERDataset(Dataset):
    # 实体类型映射（1-based，0 保留给 O）
    ENTITY2ID = {
        "address": 1, "book": 2, "company": 3, "game": 4,
        "government": 5, "movie": 6, "name": 7, "organization": 8,
        "position": 9, "scene": 10,
    }
    ID2ENTITY = {v: k for k, v in ENTITY2ID.items()}
    NUM_LABELS = 21  # O(0) + 10 种实体类型 × 2 (B/I)

    def __init__(self, data_path, tokenizer, max_seq_length=128,
                 knowledge = None, knowledge_sources = None,
                 augment_multiplier=0.0, augment_seed=None, augment_mode="template"):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.knowledge = knowledge  # 向后兼容: 单个知识源
        self.knowledge_sources = knowledge_sources  # 新版: {name: source} dict
        with open(data_path, "r", encoding="utf-8") as f:
            self.samples = json.load(f)
        self.original_sample_count = len(self.samples)
        self.augmented_sample_count = 0
        self.augmented_start_index = self.original_sample_count
        if augment_multiplier and augment_multiplier > 0:
            augment_count = int(round(len(self.samples) * augment_multiplier))
            seen_texts = {sample["text"] for sample in self.samples}
            # 硬性防泄漏：把同目录 dev.json（与 test.json，若存在）的文本也加入排除集，
            # 保证任何增强样本的整句文本都不会与验证/测试集样本完全相同
            for split_name in ("dev.json", "test.json"):
                split_path = os.path.join(os.path.dirname(data_path), split_name)
                if os.path.exists(split_path):
                    try:
                        with open(split_path, "r", encoding="utf-8") as sf:
                            seen_texts.update(s["text"] for s in json.load(sf))
                    except (json.JSONDecodeError, OSError):
                        pass
            if augment_mode == "substitution":
                # 实体替换增强：基于真实训练句，保留自然上下文分布
                from src.data.augmentation import build_substitution_samples
                real_samples = [dict(s) for s in self.samples]
                self.samples.extend(
                    build_substitution_samples(
                        real_samples, augment_count,
                        seed=augment_seed, seen_texts=seen_texts,
                    )
                )
            else:
                # 模板增强：合成 address/scene/book/game/movie 样本
                from src.data.augmentation import build_augmented_samples
                self.samples.extend(
                    build_augmented_samples(
                        augment_count,
                        seed=augment_seed,
                        seen_texts=seen_texts,
                    )
                )
            self.augmented_sample_count = len(self.samples) - self.original_sample_count

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]
        entities = sample.get("entities", [])

        encoding = self.tokenizer(
            text, max_length=self.max_seq_length, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # 生成 BIO 标签序列
        labels = torch.zeros(self.max_seq_length, dtype=torch.long)
        for ent in entities:
            start, end, etype = ent
            eid = self.ENTITY2ID.get(etype, 0)
            if eid == 0:
                continue
            tok_start = start + 1  # +1 跳过 [CLS]
            tok_end = end + 1
            if tok_end >= self.max_seq_length:
                continue
            labels[tok_start] = 2 * eid - 1  # B-X
            for pos in range(tok_start + 1, tok_end + 1):
                labels[pos] = 2 * eid       # I-X

        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "text": text,
            "idx": torch.tensor(idx, dtype=torch.long),
        }

        # 知识增强特征：支持单源 tensor 和多源 dict
        if self.knowledge_sources is not None and len(self.knowledge_sources) > 0:
            result["knowledge_vecs"] = {}
            for source_name, source in self.knowledge_sources.items():
                if source.is_built():
                    k_vecs = source.get_knowledge_vectors(text, self.max_seq_length)
                    # Gazetteer 使用整数索引 (LongTensor), 其他使用 FloatTensor
                    if source_name == "gazetteer":
                        result["knowledge_vecs"][source_name] = torch.tensor(k_vecs, dtype=torch.long)
                        # 同时提取地名词向量，增强地址语义信号
                        word_src = self.knowledge_sources.get("word_vector")
                        if word_src is not None and word_src.is_built() and hasattr(source, "get_gazetteer_word_vectors"):
                            gzv = source.get_gazetteer_word_vectors(text, self.max_seq_length, word_vector_client=word_src)
                            result["knowledge_vecs"]["gazetteer_word"] = torch.tensor(gzv, dtype=torch.float)
                    else:
                        result["knowledge_vecs"][source_name] = torch.tensor(k_vecs, dtype=torch.float)
        elif self.knowledge is not None and self.knowledge.is_built():
            k_vecs = self.knowledge.get_knowledge_vectors(text, self.max_seq_length)
            result["knowledge_vecs"] = torch.tensor(k_vecs, dtype=torch.float)

        return result

    @staticmethod
    def collate_fn(batch):
        input_ids = torch.stack([b["input_ids"] for b in batch])
        attention_mask = torch.stack([b["attention_mask"] for b in batch])
        labels = torch.stack([b["labels"] for b in batch])
        texts = [b["text"] for b in batch]

        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "texts": texts,
        }

        # 知识特征 collation: 支持单源 tensor 和多源 dict
        if "knowledge_vecs" in batch[0]:
            kv = batch[0]["knowledge_vecs"]
            if isinstance(kv, dict):
                result["knowledge_vecs"] = {}
                for source_name in kv:
                    # 保持原始 dtype (gazetteer 为 Long, 其余为 Float)
                    result["knowledge_vecs"][source_name] = torch.stack(
                        [b["knowledge_vecs"][source_name] for b in batch])
            else:
                result["knowledge_vecs"] = torch.stack([b["knowledge_vecs"] for b in batch])

        if "idx" in batch[0]:
            result["idx"] = torch.stack([b["idx"] for b in batch])
        return result

    @staticmethod
    def bio_to_entities(labels, attention_len):
        """BIO 标签序列 → (start, end, entity_type) 列表（token 级别）"""
        entities = []
        i = 0
        while i < attention_len:
            tag = int(labels[i]) if torch.is_tensor(labels) else labels[i]
            if tag == 0:  # O
                i += 1
                continue
            if tag % 2 == 1:  # B-X
                eid = (tag + 1) // 2
                etype = NERDataset.ID2ENTITY.get(eid, "O")
                if etype == "O":
                    i += 1
                    continue
                start = i
                i += 1
                while i < attention_len:
                    nt = int(labels[i]) if torch.is_tensor(labels) else labels[i]
                    if nt == tag + 1:
                        i += 1
                    else:
                        break
                entities.append((start, i - 1, etype))
            else:  # I-X 无前驱 B-X（异常但容错）
                eid = tag // 2
                etype = NERDataset.ID2ENTITY.get(eid, "O")
                if etype == "O":
                    i += 1
                    continue
                start = i
                i += 1
                while i < attention_len:
                    nt = int(labels[i]) if torch.is_tensor(labels) else labels[i]
                    if nt == tag:
                        i += 1
                    else:
                        break
                entities.append((start, i - 1, etype))
        return entities
