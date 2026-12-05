# -*- coding: utf-8 -*-
"""GlobalPointer 多模型投票集成推理器（封装 artifact）

将多个 GlobalPointer checkpoint 封装为统一预测入口：
- 每个模型独立解码 span（阈值 0）
- 跨模型按 (type, start, end) 投票，票数 >= 逐类型阈值 保留
- 支持 predict()（集成）与 predict_single()（单模型对照）
"""
import os
from collections import Counter

import torch

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.global_pointer_ner import GlobalPointerNERModel


class GPEnsembleModel:
    def __init__(self, config, state_dicts, thresholds=None, device=None):
        self.config = config
        self.thresholds = dict(thresholds or {})
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        local_path = config["model"].get("local_model_path", "data/models/chinese-roberta-wwm-ext-large")
        if os.path.exists(os.path.join(local_path, "vocab.txt")):
            self.tokenizer = CharTokenizer.from_model_path(local_path)
        else:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                config["model"]["encoder_name"], local_files_only=True)

        self.models = []
        for sd in state_dicts:
            m = GlobalPointerNERModel(config)
            m.load_state_dict(sd)
            m.to(self.device).eval()
            self.models.append(m)
        self.n_models = len(self.models)

    def _default_min_vote(self):
        return (self.n_models + 1) // 2

    def _vote(self, entity_sets):
        counts = Counter(e for es in entity_sets for e in es)
        default_k = self.thresholds.get("default", self._default_min_vote())
        return [e for e, cnt in counts.items() if cnt >= self.thresholds.get(e[2], default_k)]

    def _encode(self, text, max_seq_length):
        encoding = self.tokenizer(
            text, max_length=max_seq_length, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        return (encoding["input_ids"].to(self.device),
                encoding["attention_mask"].to(self.device))

    def predict(self, text, max_seq_length=128):
        """多模型投票集成预测"""
        input_ids, attention_mask = self._encode(text, max_seq_length)
        entity_sets = []
        with torch.no_grad():
            for m in self.models:
                scores = m(input_ids=input_ids, attention_mask=attention_mask)["scores"]
                spans = m.decode(scores[0:1], attention_mask[0], threshold=0.0)
                entity_sets.append(set(spans))
        merged = self._vote(entity_sets)
        return self._to_output(text, merged)

    def predict_single(self, text, max_seq_length=128, model_idx=0):
        """单模型预测（用于前端 Baseline 对照）"""
        input_ids, attention_mask = self._encode(text, max_seq_length)
        with torch.no_grad():
            m = self.models[model_idx]
            scores = m(input_ids=input_ids, attention_mask=attention_mask)["scores"]
            spans = m.decode(scores[0:1], attention_mask[0], threshold=0.0)
        return self._to_output(text, spans)

    @staticmethod
    def _to_output(text, spans):
        decoded = []
        for s, e, t in spans:
            if s < 0 or e >= len(text) or s > e:
                continue
            decoded.append({
                "text": text[s:e + 1],
                "type": t,
                "start": s,
                "end": e,
                "score": 1.0,
            })
        decoded.sort(key=lambda x: (x["start"], x["end"]))
        return decoded

    def save(self, path):
        torch.save({
            "model_type": "globalpointer",
            "config": self.config,
            "state_dicts": [m.state_dict() for m in self.models],
            "thresholds": self.thresholds,
            "n_models": self.n_models,
        }, path)

    @classmethod
    def load(cls, path, device=None):
        data = torch.load(path, map_location="cpu")
        assert data.get("model_type") == "globalpointer", "不是 GlobalPointer 集成 artifact"
        return cls(data["config"], data["state_dicts"],
                   thresholds=data.get("thresholds"), device=device)
