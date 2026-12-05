"""OpenConcepts 中文概念知识服务 (离线版)
基于浙大/阿里开源概念图谱 OpenConcepts (AliCG, KDD 2021)
为 company/game/movie/book/name/organization/position 等非地理实体
注入实体级细粒度概念知识 (如 "腾讯→互联网公司", "原神→手机游戏")

数据来源 (Apache-2.0):
  https://raw.githubusercontent.com/OpenKG-ORG/OpenConcepts/main/dataset_part1.txt
  https://raw.githubusercontent.com/OpenKG-ORG/OpenConcepts/main/dataset_part2.txt
格式: 实体 \t {"concepts": [{"concept": ..., "score": ..., "level": ...}, ...]}

与 GeoNames 互补: 过滤掉地理类概念 (地点/城市/景点等)，避免知识重合。
自动下载 → 过滤 → 构建缓存 → 秒级复用
"""
import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

OPENCONCEPTS_BASE = "https://raw.githubusercontent.com/OpenKG-ORG/OpenConcepts/main"
DUMP_URLS = [
    f"{OPENCONCEPTS_BASE}/dataset_part1.txt",
    f"{OPENCONCEPTS_BASE}/dataset_part2.txt",
]

# 概念关键词 → CLUENER2020 类型 (address/scene 由 GeoNames 覆盖，此处不纳入)
CONCEPT_CATEGORIES = {
    "name": (
        "人物", "演员", "歌手", "作家", "导演", "运动员", "政治家", "主持人",
        "艺人", "明星", "诗人", "画家", "科学家", "企业家", "教授", "学者",
        "教练", "选手", "模特", "主播", "角色", "虚拟人物",
    ),
    "company": (
        "公司", "企业", "集团", "厂商", "品牌", "银行", "保险", "证券",
        "基金", "工厂", "酒店", "商店", "电商",
    ),
    "organization": (
        "组织", "机构", "协会", "学会", "联盟", "球队", "俱乐部", "大学",
        "学校", "学院", "医院", "政党", "社团", "基金会", "乐团", "战队",
        "工会", "教会", "研究院", "研究所",
    ),
    "government": (
        "政府", "机关", "部门", "法院", "检察院", "军队", "部队", "公安",
        "派出所", "大使馆", "领事馆", "委员会",
    ),
    "game": ("游戏", "手游", "网游", "电竞"),
    "movie": (
        "电影", "电视剧", "影视", "动画", "纪录片", "综艺", "节目", "影片", "动漫",
    ),
    "book": (
        "书籍", "图书", "小说", "著作", "作品", "杂志", "漫画", "报纸",
        "文献", "教材", "绘本", "诗集",
    ),
    "position": ("职位", "职务", "职称", "头衔", "官职", "岗位"),
}

# 地理类概念关键词: 命中则丢弃该概念 (GeoNames 通道已覆盖地理知识)
GEO_EXCLUDE_KEYWORDS = (
    "地点", "城市", "景点", "景区", "行政区", "地理", "省份", "国家", "地区",
    "村庄", "乡镇", "山脉", "河流", "湖泊", "公园", "建筑", "古迹", "遗址",
    "街道", "广场",
)

# 固定种子: 概念随机向量跨机器/跨次构建可复现
_CONCEPT_VEC_SEED = 42


def match_concept_categories(concept: str) -> List[str]:
    """返回概念命中的 CLUENER 类型列表 (地理类概念返回空)。"""
    if any(kw in concept for kw in GEO_EXCLUDE_KEYWORDS):
        return []
    return [
        cat for cat, keywords in CONCEPT_CATEGORIES.items()
        if any(kw in concept for kw in keywords)
    ]


class OpenConceptsKnowledge:
    """OpenConcepts 概念知识服务：实体 → 概念加权向量 (离线版)"""

    def __init__(self, knowledge_dim: int = 128):
        self.knowledge_dim = knowledge_dim
        # entity_name → [(concept, score), ...] (仅保留过滤后的概念)
        self.entity_concepts: Dict[str, List[Tuple[str, float]]] = {}
        # concept → id / 固定随机向量
        self._concept_to_id: Dict[str, int] = {}
        self._concept_vecs: Dict[int, torch.Tensor] = {}
        self._vec_generator = torch.Generator().manual_seed(_CONCEPT_VEC_SEED)
        # 热点实体向量懒缓存
        self._vec_cache: Dict[str, torch.Tensor] = {}
        self._built = False

    # ============================================================
    # 下载 + 构建
    # ============================================================

    @classmethod
    def build_from_openconcepts(
        cls,
        data_dir: str = "data/openconcepts",
        knowledge_dim: int = 128,
        cache_path: Optional[str] = None,
        min_score: float = 0.5,
    ) -> "OpenConceptsKnowledge":
        """从 OpenConcepts dump 构建知识缓存 (自动下载, 首次约 2-4 分钟)"""
        knowledge = cls(knowledge_dim=knowledge_dim)

        if cache_path and knowledge.load_cache(cache_path):
            return knowledge

        os.makedirs(data_dir, exist_ok=True)

        total_lines = 0
        kept = 0
        category_counts = {cat: 0 for cat in CONCEPT_CATEGORIES}

        for url in DUMP_URLS:
            fname = url.rsplit("/", 1)[-1]
            local_path = os.path.join(data_dir, fname)
            if not os.path.exists(local_path):
                logger.info("下载 OpenConcepts %s (约 90MB) ...", fname)
                cls._download_file(url, local_path)

            logger.info("解析 %s ...", fname)
            with open(local_path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    total_lines += 1
                    if total_lines % 1_000_000 == 0:
                        logger.info("  扫描进度: %dM 行, 保留 %d 实体",
                                    total_lines // 1_000_000, kept)
                    parts = line.rstrip("\n").split("\t", 1)
                    if len(parts) != 2:
                        continue
                    entity, payload = parts[0].strip(), parts[1]
                    if not (2 <= len(entity) <= 15):
                        continue
                    try:
                        info = json.loads(payload)
                    except json.JSONDecodeError:
                        continue

                    concepts = []
                    hit_cats = set()
                    for c in info.get("concepts", []):
                        name = c.get("concept", "")
                        score = float(c.get("score", 0.0))
                        if not name or score < min_score:
                            continue
                        cats = match_concept_categories(name)
                        if not cats:
                            continue
                        concepts.append((name, score))
                        hit_cats.update(cats)

                    if not concepts:
                        continue
                    if entity in knowledge.entity_concepts:
                        continue
                    knowledge.entity_concepts[entity] = concepts
                    knowledge._register_concepts(concepts)
                    kept += 1
                    for cat in hit_cats:
                        category_counts[cat] += 1

        knowledge._built = True
        logger.info(
            "OpenConcepts 构建完成: %d/%d 实体保留, %d 概念, 类型分布 %s",
            kept, total_lines, len(knowledge._concept_to_id), category_counts,
        )

        if cache_path:
            knowledge.save_cache(cache_path)
        return knowledge

    @classmethod
    def build_from_config(cls, config: dict) -> "OpenConceptsKnowledge":
        """按 config.yaml 的 openconcepts_* 配置构建。"""
        mc = config.get("model", {})
        return cls.build_from_openconcepts(
            data_dir=mc.get("openconcepts_data_dir", "data/openconcepts"),
            knowledge_dim=mc.get("openconcepts_dim", 128),
            cache_path=mc.get("openconcepts_cache", "data/processed/openconcepts_cache.json"),
            min_score=mc.get("openconcepts_min_score", 0.5),
        )

    @staticmethod
    def _download_file(url: str, dest: str):
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "NER-OpenConcepts/1.0"})
        tmp = dest + ".part"
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp, dest)
        logger.info("已下载: %s", os.path.basename(dest))

    # ============================================================
    # 向量编码
    # ============================================================

    def _register_concepts(self, concepts: List[Tuple[str, float]]):
        for name, _ in concepts:
            if name not in self._concept_to_id:
                cid = len(self._concept_to_id)
                self._concept_to_id[name] = cid
                self._concept_vecs[cid] = torch.randn(
                    self.knowledge_dim, generator=self._vec_generator) * 0.1

    def _entity_to_vector(self, entity: str) -> torch.Tensor:
        if entity in self._vec_cache:
            return self._vec_cache[entity]
        concepts = self.entity_concepts.get(entity)
        if not concepts:
            return torch.zeros(self.knowledge_dim)
        vec = torch.zeros(self.knowledge_dim)
        weight_sum = 0.0
        for name, score in concepts:
            vec = vec + score * self._concept_vecs[self._concept_to_id[name]]
            weight_sum += score
        if weight_sum > 0:
            vec = vec / weight_sum
        self._vec_cache[entity] = vec
        return vec

    # ============================================================
    # 推理
    # ============================================================

    def _find_matching_entities(self, text: str) -> List[Tuple[int, int, torch.Tensor]]:
        matches = []
        n = len(text)
        for start in range(n):
            for length in range(2, min(16, n - start + 1)):
                end = start + length - 1
                sub = text[start:end + 1]
                if sub in self.entity_concepts:
                    matches.append((start, end, self._entity_to_vector(sub)))
        return matches

    def get_knowledge_vectors(self, text: str, max_seq_length: int) -> List[List[float]]:
        zero_vec = torch.zeros(self.knowledge_dim)
        char_vecs = [zero_vec.clone() for _ in range(len(text))]

        matches = self._find_matching_entities(text)
        for start, end, vec in matches:
            for i in range(start, end + 1):
                char_vecs[i] = char_vecs[i] + vec

        for i in range(len(text)):
            norm = char_vecs[i].norm()
            if norm > 0:
                char_vecs[i] = char_vecs[i] / norm

        result = [torch.zeros(self.knowledge_dim)]
        result.extend(char_vecs[:max_seq_length - 1])
        while len(result) < max_seq_length:
            result.append(torch.zeros(self.knowledge_dim))

        return torch.stack(result).tolist()

    def get_vocab_size(self) -> int:
        return max(self.knowledge_dim, 1)

    def get_entity_categories(self, name: str) -> List[str]:
        """返回实体概念命中的 CLUENER 类型 (用于覆盖率分析)。"""
        cats = set()
        for concept, _ in self.entity_concepts.get(name, []):
            cats.update(match_concept_categories(concept))
        return sorted(cats)

    def is_built(self) -> bool:
        return self._built

    # ============================================================
    # 缓存持久化
    # ============================================================

    def save_cache(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        data = {
            "entity_concepts": self.entity_concepts,
            "concept_to_id": self._concept_to_id,
            "concept_vecs": {str(k): v.tolist() for k, v in self._concept_vecs.items()},
            "knowledge_dim": self.knowledge_dim,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        logger.info("OpenConcepts 缓存已保存: %s (%d 实体)", path, len(self.entity_concepts))

    @staticmethod
    def _binary_cache_path(path: str) -> str:
        if path.endswith(".json"):
            return path[:-5] + ".pt"
        return path

    def save_cache_binary(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        data = {
            "entity_concepts": self.entity_concepts,
            "concept_to_id": self._concept_to_id,
            "concept_vecs": {int(k): v.clone() for k, v in self._concept_vecs.items()},
            "knowledge_dim": self.knowledge_dim,
        }
        torch.save(data, path)
        logger.info("OpenConcepts 二进制缓存已保存: %s (%d 实体)", path, len(self.entity_concepts))

    def load_cache_binary(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        data = torch.load(path, map_location="cpu")
        self._restore_from_data(data)
        logger.info("OpenConcepts 二进制缓存已加载: %s (%d 实体, %d 概念)",
                    path, len(self.entity_concepts), len(self._concept_to_id))
        return True

    def load_cache(self, path: str) -> bool:
        binary_path = self._binary_cache_path(path)
        if os.path.exists(binary_path):
            return self.load_cache_binary(binary_path)
        if not os.path.exists(path):
            return False
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["concept_vecs"] = {
            int(k): torch.tensor(v) for k, v in data.get("concept_vecs", {}).items()
        }
        self._restore_from_data(data)
        logger.info("OpenConcepts 缓存已加载: %s (%d 实体, %d 概念)",
                    path, len(self.entity_concepts), len(self._concept_to_id))
        return True

    def _restore_from_data(self, data: dict):
        self.entity_concepts = {
            k: [tuple(c) for c in v]
            for k, v in data.get("entity_concepts", {}).items()
        }
        self._concept_to_id = data.get("concept_to_id", {})
        self._concept_vecs = {int(k): v for k, v in data.get("concept_vecs", {}).items()}
        self.knowledge_dim = int(data.get("knowledge_dim", self.knowledge_dim))
        self._vec_cache = {}
        self._built = True