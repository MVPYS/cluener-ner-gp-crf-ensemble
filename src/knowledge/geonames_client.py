"""GeoNames 地理知识服务 (离线版)
基于 GeoNames 开源地理数据库 (https://www.geonames.org/)
为文本中的地址/场景实体注入地理属性知识

数据来源:
  https://download.geonames.org/export/dump/CN.zip          (中国地理特征)
  https://download.geonames.org/export/dump/alternateNamesV2.zip  (多语言名称, 含中文)
  https://download.geonames.org/export/dump/featureCodes_en.txt   (特征码描述)

自动下载 → 构建缓存 → 秒级复用
"""
import logging
import os
import json
import zipfile
import io
from collections import defaultdict
from typing import List, Dict, Optional, Tuple
import torch

logger = logging.getLogger(__name__)

# GeoNames feature class → CLUENER2020 类型映射 + 描述
FEATURE_CLASS_INFO = {
    "P": {
        "type": "address",
        "label": "populated place",
        "desc_cn": "居民点/城市/村镇",
        "attrs": ["population", "admin_region", "coordinates"],
    },
    "A": {
        "type": "address",
        "label": "administrative region",
        "desc_cn": "行政区/国家/省份",
        "attrs": ["admin_level", "population", "coordinates"],
    },
    "T": {
        "type": "scene",
        "label": "mountain/hill",
        "desc_cn": "山峰/山丘/山口",
        "attrs": ["elevation", "coordinates", "mountain_range"],
    },
    "H": {
        "type": "scene",
        "label": "water body",
        "desc_cn": "河流/湖泊/海洋",
        "attrs": ["coordinates", "water_type"],
    },
    "L": {
        "type": "scene",
        "label": "park/area",
        "desc_cn": "公园/保护区/区域",
        "attrs": ["coordinates", "area_type"],
    },
    "S": {
        "type": "scene",
        "label": "spot/building",
        "desc_cn": "景点/建筑/设施",
        "attrs": ["coordinates", "spot_type"],
    },
}

ADDRESS_FEATURE_TYPES = {"居民点/城市/村镇", "行政区/国家/省份"}
SCENE_FEATURE_TYPES = {
    "公园/保护区/区域",
    "河流/湖泊/海洋",
    "山峰/山丘/山口",
    "景点/建筑/设施",
}


def infer_entity_class_from_attrs(attrs):
    """从 GeoNames 属性反推 feature_class，兼容旧缓存。"""
    if not attrs:
        return ""
    attr_map = dict(attrs)
    feature_type = attr_map.get("feature_type", "")
    if feature_type in ADDRESS_FEATURE_TYPES:
        return "A" if feature_type == "行政区/国家/省份" else "P"
    if feature_type in SCENE_FEATURE_TYPES:
        if feature_type == "景点/建筑/设施":
            return "S"
        if feature_type == "公园/保护区/区域":
            return "L"
        if feature_type == "河流/湖泊/海洋":
            return "H"
        return "T"
    return ""


# GeoNames 下载 URL
GEONAMES_BASE = "https://download.geonames.org/export/dump"
CN_URL = f"{GEONAMES_BASE}/CN.zip"
ALTNAMES_URL = f"{GEONAMES_BASE}/alternateNamesV2.zip"
FEATCODES_URL = f"{GEONAMES_BASE}/featureCodes_en.txt"


class GeoNamesKnowledge:
    """GeoNames 地理知识服务：实体 → 属性向量 (离线版)"""

    def __init__(self, knowledge_dim: int = 128):
        self.knowledge_dim = knowledge_dim

        # entity_name → [(attr, value), ...]
        self.entity_attrs: Dict[str, List[Tuple[str, str]]] = {}
        # entity_name → 预计算的知识向量
        self.entity_vectors: Dict[str, torch.Tensor] = {}
        # entity_name → feature_class (P/A/T/H/L/S)
        self.entity_classes: Dict[str, str] = {}
        # attribute → id
        self._attr_to_id: Dict[str, int] = {"<PAD>": 0}
        # attribute_id → 固定随机向量
        self._attr_vecs: Dict[int, torch.Tensor] = {0: torch.zeros(knowledge_dim)}
        self._scene_names = None

        self._built = False

    # ============================================================
    # 下载 + 构建
    # ============================================================

    @classmethod
    def build_from_geonames(
        cls,
        data_dir: str = "data/geonames",
        knowledge_dim: int = 128,
        cache_path: Optional[str] = None,
    ) -> "GeoNamesKnowledge":
        """从 GeoNames 构建知识缓存

        自动下载 CN.zip + alternateNamesV2.zip (如果本地没有)
        """
        knowledge = cls(knowledge_dim=knowledge_dim)

        # 尝试加载已有缓存
        if cache_path and knowledge.load_cache(cache_path):
            return knowledge

        os.makedirs(data_dir, exist_ok=True)

        # Step 1: 下载/加载中国地理特征
        cn_path = os.path.join(data_dir, "CN.txt")
        if not os.path.exists(cn_path):
            logger.info("下载 GeoNames CN.zip ...")
            cls._download_and_extract(CN_URL, data_dir, "CN.txt")

        # Step 2: 读取特征码描述
        featcodes_path = os.path.join(data_dir, "featureCodes_en.txt")
        if not os.path.exists(featcodes_path):
            logger.info("下载 featureCodes_en.txt ...")
            cls._download_file(FEATCODES_URL, featcodes_path)

        feat_descriptions = cls._parse_feature_codes(featcodes_path)

        # Step 3: 解析 CN.txt → 收集 geonameid + 基础信息
        logger.info("解析 CN.txt (%s) ...", cn_path)
        geo_features = {}  # geonameid → {name, class, code, admin1, pop, elevation, lat, lon}

        with open(cn_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 19:
                    continue
                gid = int(parts[0])
                feat_class = parts[6]
                feat_code = parts[7]

                # 只保留 address/scene 相关的类型
                if feat_class not in FEATURE_CLASS_INFO:
                    continue

                geo_features[gid] = {
                    "ascii_name": parts[2],
                    "feat_class": feat_class,
                    "feat_code": feat_code,
                    "admin1": parts[10] if len(parts) > 10 else "",
                    "admin2": parts[11] if len(parts) > 11 else "",
                    "population": int(parts[14]) if len(parts) > 14 and parts[14] else 0,
                    "elevation": parts[15] if len(parts) > 15 else "",
                    "lat": parts[4] if len(parts) > 4 else "",
                    "lon": parts[5] if len(parts) > 5 else "",
                }

        logger.info(
            "CN.txt: %d 地理特征 (address/scene 相关)", len(geo_features)
        )

        # Step 4: 解析 alternateNames → 只取中文名
        alt_path = os.path.join(data_dir, "alternateNamesV2.txt")
        if not os.path.exists(alt_path):
            logger.info("下载 GeoNames alternateNamesV2.zip (约 200MB, 需要 2-3 分钟) ...")
            cls._download_and_extract(ALTNAMES_URL, data_dir, "alternateNamesV2.txt")

        logger.info("解析 alternateNamesV2.txt 提取中文名 ...")
        zh_names = defaultdict(list)  # geonameid → [中文名1, 中文名2, ...]

        with open(alt_path, "r", encoding="utf-8", errors="replace") as f:
            line_count = 0
            for line in f:
                line_count += 1
                if line_count % 10_000_000 == 0:
                    logger.info("  扫描进度: %dM 行", line_count // 1_000_000)

                parts = line.strip().split("\t")
                if len(parts) < 4:
                    continue

                isolang = parts[2]
                if isolang not in ("zh", "zh-CN", "zh-Hans", "zh-Hant", "chi", "zho"):
                    continue

                try:
                    gid = int(parts[1])
                except ValueError:
                    continue

                if gid in geo_features:
                    name = parts[3].strip()
                    if name and len(name) >= 2:
                        zh_names[gid].append(name)

        logger.info(
            "alternateNames: %dM 行, 命中 %d 个中文实体",
            line_count // 1_000_000, len(zh_names),
        )

        # Step 5: 构建实体缓存
        logger.info("构建实体属性缓存 ...")
        for gid, names in zh_names.items():
            feat = geo_features[gid]
            feat_class = feat["feat_class"]
            feat_code = feat["feat_code"]
            fc_info = FEATURE_CLASS_INFO.get(feat_class, {})

            # 构造属性
            attrs = []

            # 基础属性
            attrs.append(("feature_type", fc_info.get("desc_cn", feat_class)))
            code_desc = feat_descriptions.get(f"{feat_class}.{feat_code}", feat_code)
            attrs.append(("feature_detail", code_desc))

            # 地理属性
            if feat["population"] > 0:
                pop_str = str(feat["population"])
                if feat["population"] >= 1_000_000:
                    attrs.append(("population_level", "large_city"))
                elif feat["population"] >= 100_000:
                    attrs.append(("population_level", "city"))
                elif feat["population"] >= 10_000:
                    attrs.append(("population_level", "town"))
                else:
                    attrs.append(("population_level", "village"))

            if feat["elevation"]:
                try:
                    elev = float(feat["elevation"])
                    if elev > 3000:
                        attrs.append(("elevation_level", "high_mountain"))
                    elif elev > 1000:
                        attrs.append(("elevation_level", "mountain"))
                    elif elev > 200:
                        attrs.append(("elevation_level", "hill"))
                    else:
                        attrs.append(("elevation_level", "lowland"))
                except ValueError:
                    pass

            if feat["admin1"]:
                attrs.append(("admin_region", feat["admin1"]))

            # 坐标离散化
            if feat["lat"] and feat["lon"]:
                try:
                    lat = float(feat["lat"])
                    lon = float(feat["lon"])
                    lat_band = f"lat_{int(lat // 10)}"
                    lon_band = f"lon_{int(lon // 10)}"
                    attrs.append(("lat_band", lat_band))
                    attrs.append(("lon_band", lon_band))
                except ValueError:
                    pass

            # 为每个中文名注册
            for name in names:
                if name not in knowledge.entity_attrs:
                    knowledge.entity_attrs[name] = attrs
                    knowledge.entity_vectors[name] = knowledge._entity_to_vector(attrs)
                    knowledge.entity_classes[name] = feat_class

        knowledge._built = True
        logger.info(
            "GeoNames 构建完成: %d 实体, %d 属性类型",
            len(knowledge.entity_attrs), len(knowledge._attr_to_id) - 1,
        )

        # Step 6: 保存缓存
        if cache_path:
            knowledge.save_cache(cache_path)

        return knowledge

    # ============================================================
    # 下载工具
    # ============================================================

    @staticmethod
    def _download_file(url: str, dest: str):
        import urllib.request
        req = urllib.request.Request(url, headers={"User-Agent": "NER-GeoNames/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            with open(dest, "wb") as f:
                f.write(resp.read())
        logger.info("已下载: %s", os.path.basename(dest))

    @staticmethod
    def _download_and_extract(url: str, dest_dir: str, target_file: str):
        import urllib.request
        dest = os.path.join(dest_dir, target_file)
        if os.path.exists(dest):
            return

        logger.info("下载并解压: %s", url)
        req = urllib.request.Request(url, headers={"User-Agent": "NER-GeoNames/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = resp.read()

        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            # 找到目标文件
            names = zf.namelist()
            for name in names:
                if name.endswith(target_file) or name == target_file:
                    with zf.open(name) as src:
                        with open(dest, "wb") as dst:
                            dst.write(src.read())
                    logger.info("已解压: %s", target_file)
                    return
            # 没找到完全匹配，取第一个匹配的
            for name in names:
                if target_file.replace(".txt", "") in name:
                    with zf.open(name) as src:
                        with open(dest, "wb") as dst:
                            dst.write(src.read())
                    logger.info("已解压: %s -> %s", name, target_file)
                    return

    @staticmethod
    def _parse_feature_codes(path: str) -> Dict[str, str]:
        """解析 featureCodes_en.txt → {code: description}"""
        codes = {}
        if not os.path.exists(path):
            return codes
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    code = parts[0].strip()
                    desc = parts[1].strip()
                    if code and desc:
                        codes[code] = desc
        return codes

    # ============================================================
    # 向量编码
    # ============================================================

    def _get_or_create_attr_vector(self, attr: str) -> torch.Tensor:
        if attr not in self._attr_to_id:
            aid = len(self._attr_to_id)
            self._attr_to_id[attr] = aid
            self._attr_vecs[aid] = torch.randn(self.knowledge_dim) * 0.1
        return self._attr_vecs[self._attr_to_id[attr]]

    def _entity_to_vector(self, attrs: List[Tuple[str, str]]) -> torch.Tensor:
        if not attrs:
            return torch.zeros(self.knowledge_dim)
        vecs = [self._get_or_create_attr_vector(attr) for attr, _ in attrs]
        return torch.stack(vecs).mean(dim=0)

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
                if sub in self.entity_vectors:
                    matches.append((start, end, self.entity_vectors[sub]))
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

    def get_entity_class(self, name: str) -> str:
        """返回实体 feature_class，旧缓存无 entity_classes 时按属性推断。"""
        if name in self.entity_classes:
            return self.entity_classes[name]
        attrs = self.entity_attrs.get(name)
        if attrs:
            return infer_entity_class_from_attrs(attrs)
        return ""

    def get_scene_names(self):
        """返回 S/T/H/L 类 GeoNames 名称集合（懒加载）。"""
        if self._scene_names is None:
            self._scene_names = {
                name for name in self.entity_attrs
                if self.get_entity_class(name) in ("S", "T", "H", "L")
            }
        return self._scene_names

    def find_scene_matches(self, text: str, max_len: int = 15):
        """在文本中查找 GeoNames S/T/H/L 名称，返回 [(char_start, char_end)]。"""
        names = self.get_scene_names()
        matches = []
        limit = min(len(text), max_len)
        for start in range(len(text)):
            for end in range(start + 2, min(len(text), start + limit) + 1):
                name = text[start:end]
                if name in names:
                    matches.append((start, end - 1))
        return matches

    def is_built(self) -> bool:
        return self._built

    # ============================================================
    # 缓存持久化
    # ============================================================

    def save_cache(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        data = {
            "entity_attrs": self.entity_attrs,
            "entity_vectors": {k: v.tolist() for k, v in self.entity_vectors.items()},
            "entity_classes": self.entity_classes,
            "attr_to_id": self._attr_to_id,
            "attr_vecs": {str(k): v.tolist() for k, v in self._attr_vecs.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        logger.info("GeoNames 缓存已保存: %s (%d 实体)", path, len(self.entity_attrs))

    @staticmethod
    def _binary_cache_path(path: str) -> str:
        if path.endswith(".json"):
            return path[:-5] + ".pt"
        return path

    def save_cache_binary(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        data = {
            "entity_attrs": self.entity_attrs,
            "entity_vectors": {k: v.clone() for k, v in self.entity_vectors.items()},
            "entity_classes": self.entity_classes,
            "attr_to_id": self._attr_to_id,
            "attr_vecs": {int(k): v.clone() for k, v in self._attr_vecs.items()},
        }
        torch.save(data, path)
        logger.info("GeoNames 二进制缓存已保存: %s (%d 实体)", path, len(self.entity_attrs))

    def load_cache_binary(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        data = torch.load(path, map_location="cpu")
        self.entity_attrs = data.get("entity_attrs", {})
        self.entity_classes = data.get("entity_classes", {})
        self.entity_vectors = data.get("entity_vectors", {})
        self._scene_names = None
        self._attr_to_id = data.get("attr_to_id", {"<PAD>": 0})
        self._attr_vecs = {
            int(k): v for k, v in data.get("attr_vecs", {}).items()
        }
        self._built = True
        logger.info(
            "GeoNames 二进制缓存已加载: %s (%d 实体, %d 属性)",
            path, len(self.entity_attrs), len(self._attr_to_id) - 1,
        )
        return True

    def load_cache(self, path: str) -> bool:
        binary_path = self._binary_cache_path(path)
        if os.path.exists(binary_path):
            return self.load_cache_binary(binary_path)
        if not os.path.exists(path):
            return False
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.entity_attrs = data.get("entity_attrs", {})
        self.entity_classes = data.get("entity_classes", {})
        self.entity_vectors = {
            k: torch.tensor(v) for k, v in data.get("entity_vectors", {}).items()
        }
        self._scene_names = None
        self._attr_to_id = data.get("attr_to_id", {"<PAD>": 0})
        self._attr_vecs = {
            int(k): torch.tensor(v) for k, v in data.get("attr_vecs", {}).items()
        }
        self._built = True
        logger.info(
            "GeoNames 缓存已加载: %s (%d 实体, %d 属性)",
            path, len(self.entity_attrs), len(self._attr_to_id) - 1,
        )
        return True
