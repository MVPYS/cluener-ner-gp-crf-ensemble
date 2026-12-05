"""集成 NER 模型 — 加载两个模型并支持 intersection/soft_voting 预测
可保存为 .pt 文件，后续直接加载用于推理。
"""
import os, math
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class EnsembleModel(nn.Module):
    """双模型集成 NER 预测器

    策略:
      - "intersection": 两个模型预测的实体取交集（高精度）
      - "soft_voting": Log-space 平均 emissions 后 CRF 解码（均衡）
      - "union": 两个模型预测的实体取并集（高召回）

    用法:
        # 创建并保存
        model = EnsembleModel(best_ckpt, swa_ckpt, config, strategy="intersection")
        model.save("outputs/ensemble_intersect.pt")

        # 加载并预测
        model = EnsembleModel.load("outputs/ensemble_intersect.pt")
        entities = model.predict("阿里巴巴集团董事局主席马云")
    """

    def __init__(self, ckpt1_path, ckpt2_path, config, strategy="intersection",
                 knowledge_sources=None, tokenizer=None):
        super().__init__()
        self.strategy = strategy
        self.ckpt1_path = ckpt1_path
        self.ckpt2_path = ckpt2_path

        from src.model.ner_model import NERModel
        from src.data.dataset import NERDataset

        wv = knowledge_sources.get("word_vector") if knowledge_sources else None

        self.model1 = NERModel(config, knowledge=wv)
        self.model2 = NERModel(config, knowledge=wv)

        ckpt1 = torch.load(ckpt1_path, map_location="cpu")
        ckpt2 = torch.load(ckpt2_path, map_location="cpu")
        self.model1.load_state_dict(ckpt1["model_state_dict"], strict=False)
        self.model2.load_state_dict(ckpt2["model_state_dict"], strict=False)

        self.model1.eval()
        self.model2.eval()

        self.tokenizer = tokenizer
        self.knowledge_sources = knowledge_sources
        self.config = config
        self.ID2ENTITY = NERDataset.ID2ENTITY

    def to(self, device):
        self.model1.to(device)
        self.model2.to(device)
        return self

    def _get_knowledge_vecs(self, text, max_seq_length):
        """构建知识向量"""
        if self.knowledge_sources is None:
            return None
        k_vecs = {}
        for name, ks in self.knowledge_sources.items():
            if ks.is_built():
                vecs = ks.get_knowledge_vectors(text, max_seq_length)
                k_vecs[name] = torch.tensor(vecs, dtype=torch.float)
        return k_vecs if k_vecs else None

    def _predict_single(self, model, text, max_seq_length, use_knowledge):
        """单模型预测，返回 (entities_list, emissions_tensor, seq_len)"""
        from src.data.dataset import NERDataset
        from src.knowledge.gazetteer_client import (
            postprocess_address_entities,
            postprocess_scene_entities,
        )

        encoding = self.tokenizer(
            text, max_length=max_seq_length, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        seq_len = attention_mask.sum().item()

        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_knowledge": use_knowledge,
        }
        if use_knowledge:
            k_vecs = self._get_knowledge_vecs(text, max_seq_length)
            if k_vecs:
                kwargs["knowledge_vecs"] = {k: v.unsqueeze(0) for k, v in k_vecs.items()}

        with torch.no_grad():
            outputs = model(**kwargs)

        pred_tags = outputs["predictions"][0]
        emissions = outputs["emissions"][0, :seq_len]
        pred_entities = NERDataset.bio_to_entities(pred_tags, seq_len)
        geo_knowledge = self.knowledge_sources.get("geonames") if self.knowledge_sources else None
        pred_entities = postprocess_address_entities(
            text, pred_entities, self.ID2ENTITY, geo_knowledge
        )
        pred_entities = postprocess_scene_entities(
            text, pred_entities, self.ID2ENTITY, geo_knowledge,
            add_missing=True,
        )

        return pred_entities, emissions, seq_len

    def predict(self, text, max_seq_length=128, use_knowledge=True):
        """集成预测入口"""
        entities1, ems1, sl1 = self._predict_single(
            self.model1, text, max_seq_length, use_knowledge)
        entities2, ems2, sl2 = self._predict_single(
            self.model2, text, max_seq_length, use_knowledge)

        if self.strategy == "intersection":
            merged = self._intersect(entities1, entities2)
            # 弱类型降阈值: address/scene 在 union 但不在 intersection 中，模式匹配通过则补入
            union = self._union(entities1, entities2)
            extra = self._relax_weak_types(text, merged, union)
            if extra:
                merged = merged + extra
        elif self.strategy == "soft_voting":
            merged = self._soft_vote(ems1, ems2, sl1)
        elif self.strategy == "union":
            merged = self._union(entities1, entities2)
        else:
            merged = entities1

        # 转为输出格式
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

    # ===== 弱类型后处理：address/scene 降阈值 =====
    _ADDR_PATTERN_CHARS = set(
        '省市区县镇乡村'  # admin
        '路街巷弄号楼栋层室座幢'  # street/building
        '苑园大厦广场中心公寓'  # area
        '东南西北'  # direction
    )
    _SCENE_PATTERN_CHARS = set(
        '山水湖海江河岛湾港'  # natural features
        '寺庙塔桥墓陵碑殿'  # cultural sites
        '园林景区公园风景古迹'  # scenic keywords
        '峡谷峰岭崖潭泉浆'  # more natural features
    )
    _SCENE_KEYWORDS = [
        '景区', '景点', '公园', '风景区',
        '古迹', '故居', '文物', '庄园',
        '湾', '海岸', '滩', '湾公园',
    ]

    @staticmethod
    def _entity_text(text, entity):
        s, e = entity[0], entity[1]
        char_start = max(0, s - 1)
        char_end = min(len(text) - 1, e - 1)
        if char_start > char_end:
            return ''
        return text[char_start:char_end + 1]

    @staticmethod
    def _geo_class(geo_knowledge, name):
        if geo_knowledge is None:
            return ''
        if hasattr(geo_knowledge, 'get_entity_class'):
            return geo_knowledge.get_entity_class(name) or ''
        return getattr(geo_knowledge, 'entity_classes', {}).get(name, '')

    @classmethod
    def _geo_class_in_span(cls, geo_knowledge, span_text, allowed_classes):
        if geo_knowledge is None or not geo_knowledge.is_built():
            return ''
        for length in range(min(len(span_text), 15), 1, -1):
            for start in range(0, len(span_text) - length + 1):
                name = span_text[start:start + length]
                if cls._geo_class(geo_knowledge, name) in allowed_classes:
                    return cls._geo_class(geo_knowledge, name)
        return ''

    @classmethod
    def _addr_confidence(cls, text, entity, geo_knowledge=None):
        span_text = cls._entity_text(text, entity)
        if not span_text:
            return 0.0
        addr_chars = sum(1 for c in span_text if c in cls._ADDR_PATTERN_CHARS or c.isdigit())
        digit_count = sum(1 for c in span_text if c.isdigit())
        score = addr_chars / len(span_text)
        if digit_count > 0 and any(c in span_text for c in '号楼栋层'):
            score += 0.3
        # GeoNames feature_class='P'(居民点) 或 'A'(行政区) 匹配
        if geo_knowledge is not None and geo_knowledge.is_built():
            # 精确匹配
            if cls._geo_class(geo_knowledge, span_text) in ('P', 'A'):
                score += 0.4
            elif cls._geo_class_in_span(geo_knowledge, span_text, ('P', 'A')):
                score += 0.3
        return min(score, 1.0)

    @classmethod
    def _scene_confidence(cls, text, entity, geo_knowledge=None):
        span_text = cls._entity_text(text, entity)
        if not span_text:
            return 0.0
        # 规则匹配
        scene_chars = sum(1 for c in span_text if c in cls._SCENE_PATTERN_CHARS)
        score = scene_chars / len(span_text)
        for kw in cls._SCENE_KEYWORDS:
            if kw in span_text:
                score += 0.3
                break
        # GeoNames feature_class='S' 景点/建筑匹配
        if geo_knowledge is not None and geo_knowledge.is_built():
            # 精确匹配 ('S' 类)
            if cls._geo_class(geo_knowledge, span_text) == 'S':
                score += 0.4
            elif cls._geo_class_in_span(geo_knowledge, span_text, ('S', 'T', 'H', 'L')):
                score += 0.3
        return min(score, 1.0)

    def _relax_weak_types(self, text, base_entities, all_entities):
        threshold = 0.35
        extra = []
        base_set = set(base_entities)
        geo_knowledge = self.knowledge_sources.get("geonames") if self.knowledge_sources else None
        for ent in all_entities:
            if ent in base_set:
                continue
            etype = ent[2]
            if etype == 'address' and self._addr_confidence(text, ent, geo_knowledge) >= threshold:
                extra.append(ent)
            elif etype == 'scene' and self._scene_confidence(text, ent, geo_knowledge) >= threshold:
                extra.append(ent)
        return extra

    def _intersect(self, e1, e2):
        return list(set(e1) & set(e2))

    def _union(self, e1, e2):
        return list(set(e1) | set(e2))

    def _soft_vote(self, ems1, ems2, seq_len):
        """Log-space 平均 + CRF 解码"""
        from src.data.dataset import NERDataset

        e1 = ems1[:seq_len]
        e2 = ems2[:seq_len]
        lp1 = torch.log_softmax(e1, dim=-1)
        lp2 = torch.log_softmax(e2, dim=-1)
        stacked = torch.stack([lp1, lp2], dim=0)
        avg_logp = torch.logsumexp(stacked, dim=0) - math.log(2.0)
        avg_logp = avg_logp.unsqueeze(0)

        mask = torch.ones(1, seq_len, dtype=torch.bool)
        tags = self.model1.crf.decode(avg_logp, mask)[0]
        tags = tags[:seq_len].cpu().tolist()
        return NERDataset.bio_to_entities(tags, seq_len)

    def save(self, path):
        """保存集成模型（含双模型权重 + 配置）"""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        save_dict = {
            "model1_state_dict": self.model1.state_dict(),
            "model2_state_dict": self.model2.state_dict(),
            "ckpt1_path": self.ckpt1_path,
            "ckpt2_path": self.ckpt2_path,
            "config": self.config,
            "strategy": self.strategy,
        }
        torch.save(save_dict, path)
        logger.info("Ensemble model saved: %s (strategy=%s)", path, self.strategy)

    @classmethod
    def load(cls, path, knowledge_sources=None, tokenizer=None):
        """加载集成模型"""
        if tokenizer is None:
            from transformers import BertTokenizer
            local_model_path = "data/models/chinese-roberta-wwm-ext"
            tokenizer = BertTokenizer.from_pretrained(local_model_path, local_files_only=True)

        save_dict = torch.load(path, map_location="cpu")
        config = save_dict["config"]
        strategy = save_dict["strategy"]

        from src.model.ner_model import NERModel
        wv = knowledge_sources.get("word_vector") if knowledge_sources else None

        instance = cls.__new__(cls)
        nn.Module.__init__(instance)
        instance.strategy = strategy
        instance.ckpt1_path = save_dict["ckpt1_path"]
        instance.ckpt2_path = save_dict["ckpt2_path"]
        instance.config = config
        instance.tokenizer = tokenizer
        instance.knowledge_sources = knowledge_sources
        from src.data.dataset import NERDataset
        instance.ID2ENTITY = NERDataset.ID2ENTITY

        instance.model1 = NERModel(config, knowledge=wv)
        instance.model2 = NERModel(config, knowledge=wv)
        instance.model1.load_state_dict(save_dict["model1_state_dict"], strict=False)
        instance.model2.load_state_dict(save_dict["model2_state_dict"], strict=False)
        instance.model1.eval()
        instance.model2.eval()

        logger.info("Ensemble model loaded: %s (strategy=%s, size=%.0fMB)",
                     path, strategy, os.path.getsize(path) / 1e6)
        return instance
