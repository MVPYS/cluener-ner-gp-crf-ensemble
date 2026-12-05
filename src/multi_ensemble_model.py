"""多模型 Ensemble 推理器。

用于将多个 NER checkpoint 封装成一个统一预测入口。
"""
import os
from collections import Counter

import torch
from transformers import AutoTokenizer

from src.data.dataset import NERDataset
from src.knowledge import (
    GazetteerKnowledge,
    GeoNamesKnowledge,
    HowNetKnowledge,
    OpenConceptsKnowledge,
    WordVectorKnowledge,
)
from src.knowledge.gazetteer_client import (
    postprocess_address_entities,
    postprocess_scene_entities,
)
from src.model.ner_model import NERModel


def build_knowledge_sources(config):
    sources = {}
    sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
        embedding_path=config["model"]["word_embed_path"],
        embedding_dim=config["model"]["word_embed_dim"],
    )
    sources["hownet"] = HowNetKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
        max_sememe_vocab=config["model"]["max_sememe_vocab"],
        sememe_dim=config["model"]["sememe_dim"],
    )
    sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
    )
    sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=config["model"]["geonames_data_dir"],
        knowledge_dim=config["model"]["geonames_dim"],
        cache_path=config["model"]["geonames_cache"],
    )
    if config["model"].get("openconcepts_enabled", True):
        sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)
    return sources


def _load_single_model(config, checkpoint_path, knowledge):
    model = NERModel(config, knowledge=knowledge)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _postprocess(text, entities, geo):
    entities = postprocess_address_entities(text, entities, NERDataset.ID2ENTITY, geo)
    return postprocess_scene_entities(
        text, entities, NERDataset.ID2ENTITY, geo, add_missing=True
    )


class MultiEnsembleModel:
    """多个 NER 模型按 majority 投票集成。"""

    def __init__(self, config, checkpoint_paths, knowledge_sources=None,
                 tokenizer=None, thresholds=None):
        self.config = config
        self.checkpoint_paths = list(checkpoint_paths)
        self.thresholds = dict(thresholds or {})
        self.knowledge_sources = knowledge_sources or build_knowledge_sources(config)
        self.geo = self.knowledge_sources.get("geonames")
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(
            config["model"]["local_model_path"], local_files_only=True
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = [
            _load_single_model(
                config, path, self.knowledge_sources["word_vector"]
            ).to(self.device)
            for path in self.checkpoint_paths
        ]

    def _knowledge_vecs(self, text, max_seq_length):
        kv = {}
        for name, source in self.knowledge_sources.items():
            if not source.is_built():
                continue
            vecs = source.get_knowledge_vectors(text, max_seq_length)
            if name == "gazetteer":
                kv[name] = torch.tensor(vecs, dtype=torch.long)
            else:
                kv[name] = torch.tensor(vecs, dtype=torch.float)

            if name == "gazetteer" and hasattr(source, "get_gazetteer_word_vectors"):
                word_src = self.knowledge_sources.get("word_vector")
                if word_src is not None and word_src.is_built():
                    gzv = source.get_gazetteer_word_vectors(
                        text, max_seq_length, word_vector_client=word_src
                    )
                    kv["gazetteer_word"] = torch.tensor(gzv, dtype=torch.float)

        if not kv:
            return None
        return {k: v.unsqueeze(0).to(self.device) for k, v in kv.items()}

    def _vote(self, entity_sets, use_knowledge):
        counts = Counter(e for entity_set in entity_sets for e in entity_set)
        if use_knowledge:
            strict_threshold = len(entity_sets) // 2 + 1
            default_threshold = self.thresholds.get("default", strict_threshold)
            def threshold_for(etype):
                return self.thresholds.get(etype, default_threshold)
        else:
            def threshold_for(etype):
                return 1  # baseline 使用 union，避免无知识时输出为空
        return [
            entity
            for entity, count in counts.items()
            if count >= threshold_for(entity[2])
        ]

    def predict(self, text, max_seq_length=128, use_knowledge=True):
        encoding = self.tokenizer(
            text,
            max_length=max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        seq_len = attention_mask.sum().item()

        if use_knowledge:
            kv = self._knowledge_vecs(text, max_seq_length)
            entity_sets = []
            for model in self.models:
                kwargs = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "use_knowledge": True,
                }
                if kv is not None:
                    kwargs["knowledge_vecs"] = kv
                with torch.no_grad():
                    outputs = model(**kwargs)
                pred_entities = NERDataset.bio_to_entities(outputs["predictions"][0], seq_len)
                entity_sets.append(set(_postprocess(text, pred_entities, self.geo)))
            merged = self._vote(entity_sets, True)
        else:
            kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "use_knowledge": False,
            }
            with torch.no_grad():
                outputs = self.models[0](**kwargs)
            pred_entities = NERDataset.bio_to_entities(outputs["predictions"][0], seq_len)
            merged = _postprocess(text, pred_entities, self.geo)

        decoded = []
        for start, end, etype in merged:
            char_start = max(0, start - 1)
            char_end = min(len(text) - 1, end - 1)
            if char_start <= char_end:
                decoded.append({
                    "text": text[char_start:char_end + 1],
                    "type": etype,
                    "start": char_start,
                    "end": char_end,
                    "score": 1.0,
                })
        return decoded

    def predict_baseline(self, text, max_seq_length=128):
        """单模型 baseline：使用最优子模型，不经过 majority 投票。"""
        encoding = self.tokenizer(
            text,
            max_length=max_seq_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        seq_len = attention_mask.sum().item()
        kv = self._knowledge_vecs(text, max_seq_length)

        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_knowledge": True,
        }
        if kv is not None:
            kwargs["knowledge_vecs"] = kv
        with torch.no_grad():
            outputs = self.models[0](**kwargs)
        pred_entities = NERDataset.bio_to_entities(outputs["predictions"][0], seq_len)
        merged = _postprocess(text, pred_entities, self.geo)

        decoded = []
        for start, end, etype in merged:
            char_start = max(0, start - 1)
            char_end = min(len(text) - 1, end - 1)
            if char_start <= char_end:
                decoded.append({
                    "text": text[char_start:char_end + 1],
                    "type": etype,
                    "start": char_start,
                    "end": char_end,
                    "score": 1.0,
                })
        return decoded

    def save(self, path):
        torch.save({
            "config": self.config,
            "checkpoint_paths": self.checkpoint_paths,
            "mode": "majority",
            "thresholds": self.thresholds,
        }, path)

    @classmethod
    def load(cls, path, knowledge_sources=None, tokenizer=None):
        data = torch.load(path, map_location="cpu")
        return cls(
            data["config"],
            data["checkpoint_paths"],
            knowledge_sources=knowledge_sources,
            tokenizer=tokenizer,
            thresholds=data.get("thresholds"),
        )
