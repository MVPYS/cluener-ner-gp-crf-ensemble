"""地址地名词典知识服务
基于中国行政区划全量县级数据（2724条）+ CLUENER2020 训练数据地址模式，
为每个 token 标注地址地名特征（12维）：行政区划等级、路街后缀、楼号后缀、区域后缀、数字、方位、地名库匹配、上下文后缀/数字、边界强度、门牌模式、地址密度。
同时提供 address 实体后处理规则。
"""
import os
import re
import logging
from typing import List, Dict, Tuple
import torch

logger = logging.getLogger(__name__)

# 内置核心地名（省级+市级，作为后备，主要数据从外部文件加载）
_PROVINCES = [
    "北京", "天津", "上海", "重庆", "河北", "山西", "辽宁", "吉林", "黑龙江",
    "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南", "湖北", "湖南",
    "广东", "广西", "海南", "四川", "贵州", "云南", "西藏", "陕西", "甘肃",
    "青海", "宁夏", "新疆", "内蒙古", "香港", "澳门", "台湾",
]

_CITIES = [
    "石家庄", "唐山", "秦皇岛", "邯郸", "邢台", "保定", "张家口", "承德",
    "沧州", "廊坊", "衡水", "太原", "大同", "阳泉", "长治", "晋城", "朔州",
    "晋中", "运城", "忻州", "临汾", "吕梁", "沈阳", "大连", "鞍山", "抚顺",
    "本溪", "丹东", "锦州", "营口", "阜新", "辽阳", "盘锦", "铁岭", "朝阳",
    "葫芦岛", "长春", "吉林", "四平", "辽源", "通化", "白山", "松原", "白城",
    "哈尔滨", "齐齐哈尔", "鸡西", "鹤岗", "双鸭山", "大庆", "伊春",
    "佳木斯", "七台河", "牡丹江", "黑河", "绥化", "南京", "无锡", "徐州",
    "常州", "苏州", "南通", "连云港", "淮安", "盐城", "扬州", "镇江", "泰州",
    "宿迁", "杭州", "宁波", "温州", "嘉兴", "湖州", "绍兴", "金华", "衢州",
    "舟山", "台州", "丽水", "合肥", "芜湖", "蚌埠", "淮南", "马鞍山", "淮北",
    "铜陵", "安庆", "黄山", "滁州", "阜阳", "宿州", "六安", "亳州", "池州",
    "宣城", "福州", "厦门", "莆田", "三明", "泉州", "漳州", "南平", "龙岩",
    "宁德", "南昌", "景德镇", "萍乡", "九江", "新余", "鹰潭", "赣州", "吉安",
    "宜春", "抚州", "上饶", "济南", "青岛", "淄博", "枣庄", "东营", "烟台",
    "潍坊", "济宁", "泰安", "威海", "日照", "临沂", "德州", "聊城", "滨州",
    "菏泽", "郑州", "开封", "洛阳", "平顶山", "安阳", "鹤壁", "新乡", "焦作",
    "濮阳", "许昌", "漯河", "三门峡", "南阳", "商丘", "信阳", "周口", "驻马店",
    "武汉", "黄石", "十堰", "宜昌", "襄阳", "鄂州", "荆门", "孝感", "荆州",
    "黄冈", "咸宁", "随州", "长沙", "株洲", "湘潭", "衡阳", "邵阳", "岳阳",
    "常德", "张家界", "益阳", "郴州", "永州", "怀化", "娄底", "广州", "韶关",
    "深圳", "珠海", "汕头", "佛山", "江门", "湛江", "茂名", "肇庆", "惠州",
    "梅州", "汕尾", "河源", "阳江", "清远", "东莞", "中山", "潮州", "揭阳",
    "云浮", "南宁", "柳州", "桂林", "梧州", "北海", "防城港", "钦州", "贵港",
    "玉林", "百色", "贺州", "河池", "来宾", "崇左", "海口", "三亚",
    "成都", "绵阳", "自贡", "攀枝花", "泸州", "德阳", "广元", "遂宁", "内江",
    "乐山", "南充", "眉山", "宜宾", "广安", "达州", "雅安", "巴中", "资阳",
    "贵阳", "六盘水", "遵义", "安顺", "毕节", "铜仁", "昆明", "曲靖", "玉溪",
    "保山", "昭通", "丽江", "普洱", "临沧", "拉萨", "日喀则", "昌都", "林芝",
    "山南", "西安", "铜川", "宝鸡", "咸阳", "渭南", "延安", "汉中", "榆林",
    "安康", "商洛", "兰州", "嘉峪关", "金昌", "白银", "天水", "武威", "张掖",
    "平凉", "酒泉", "庆阳", "定西", "陇南", "西宁", "海东", "银川", "石嘴山",
    "吴忠", "固原", "中卫", "乌鲁木齐", "克拉玛依", "吐鲁番", "哈密",
    "延边", "三沙", "儋州", "海东",
]

# 常见地址后缀（按强度分级）
_ADDRESS_SUFFIX_STRONG = [
    "省", "市", "区", "县", "镇", "乡", "村",
]
_ADDRESS_SUFFIX_STREET = [
    "路", "街", "巷", "弄", "大道", "大街", "胡同", "里",
]
_ADDRESS_SUFFIX_BUILDING = [
    "号", "楼", "栋", "单元", "室", "层", "座", "幢",
]
_ADDRESS_SUFFIX_AREA = [
    "苑", "园", "小区", "新村", "花园", "广场", "大厦", "中心",
    "公寓", "山庄", "半岛", "街道",
]
# 所有后缀合并
_ADDRESS_SUFFIXES = (
    _ADDRESS_SUFFIX_STRONG + _ADDRESS_SUFFIX_STREET +
    _ADDRESS_SUFFIX_BUILDING + _ADDRESS_SUFFIX_AREA
)

# 数字模式匹配（门牌号：数字 + 号/楼/层/室）
_NUMBER_PATTERN = re.compile(r'\d+')
_ADDRESS_NUMBER_SUFFIX = re.compile(r'[\d零一二三四五六七八九十百千万]+(?:号|楼|栋|层|室|单元|座|幢)')


def _default_gazetteer_path() -> str:
    """默认县级地名文件路径"""
    candidates = [
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "dictionaries", "china_counties.txt"),
        os.path.join(os.path.dirname(__file__), "data", "dictionaries", "china_counties.txt"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return os.path.abspath(p)
    return ""


class GazetteerKnowledge:
    """地址地名词典知识：token → 地址地名特征向量 [3维]"""

    def __init__(self, gazetteer_path: str = None):
        self._gazetteer_path = gazetteer_path
        self._gazetteer: set = set()
        self._suffixes: set = set(_ADDRESS_SUFFIXES)
        self._strong_suffixes: set = set(_ADDRESS_SUFFIX_STRONG)
        self._built = False

    def build_vocabulary(self, texts: List[str]):
        """加载内置地名 + 外部县级数据文件"""
        # 内置省级/市级
        self._gazetteer.update(_PROVINCES)
        self._gazetteer.update(_CITIES)

        # 外部县级数据文件（2200+ 条）
        gpath = self._gazetteer_path or _default_gazetteer_path()
        if gpath and os.path.exists(gpath):
            with open(gpath, "r", encoding="utf-8") as f:
                for line in f:
                    w = line.strip()
                    if w:
                        self._gazetteer.add(w)
            logger.info("加载县级地名: %s (%d 条)", os.path.basename(gpath),
                         sum(1 for _ in open(gpath, encoding="utf-8")))

        self._built = True
        logger.info("地址地名词典: %d 条地名, %d 个后缀已加载",
                     len(self._gazetteer), len(self._suffixes))

    # ===== 字符级地址模式特征（12 维 / learnable embedding 8 类型） =====
    _ADMIN_CHARS = {
        '省': 1.0, '市': 0.8, '区': 0.6, '县': 0.6,
        '镇': 0.4, '乡': 0.4, '村': 0.2, '旗': 0.5,
    }
    _STREET_SUFFIX_CHARS = set('路街巷弄')
    _BUILDING_SUFFIX_CHARS = set('号楼栋层室座幢')
    _AREA_SUFFIX_CHARS = set('苑园场厦')
    _DIRECTION_CHARS = set('东南西北中')
    # Aliases for _classify_char (learnable embedding)
    _STREET_CHARS = _STREET_SUFFIX_CHARS
    _BUILDING_CHARS = _BUILDING_SUFFIX_CHARS
    _AREA_CHARS = _AREA_SUFFIX_CHARS
    _ALL_SUFFIX_CHARS = (set(_ADMIN_CHARS.keys()) | _STREET_SUFFIX_CHARS |
                         _BUILDING_SUFFIX_CHARS | _AREA_SUFFIX_CHARS)

    def _compute_char_features(self, text: str, char_idx: int) -> list:
        ch = text[char_idx]
        feats = [0.0] * 12
        L = len(text)

        feats[0] = self._ADMIN_CHARS.get(ch, 0.0)

        feats[1] = 1.0 if ch in self._STREET_SUFFIX_CHARS else 0.0
        if char_idx + 1 < L and text[char_idx:char_idx+2] in ('大道', '大街', '胡同'):
            feats[1] = 1.0

        feats[2] = 1.0 if ch in self._BUILDING_SUFFIX_CHARS else 0.0
        if char_idx + 1 < L and text[char_idx:char_idx+2] == '单元':
            feats[2] = 1.0

        for aw in ('苑', '园', '小区', '新村', '花园',
                   '广场', '大厦', '中心', '公寓',
                   '山庄', '半岛', '街道'):
            end = char_idx + len(aw)
            if end <= L and text[char_idx:end] == aw:
                feats[3] = 1.0
                break

        if ch.isdigit() or ch in '零一二三四五六七八九十百千万':
            feats[4] = 1.0

        feats[5] = 1.0 if ch in self._DIRECTION_CHARS else 0.0

        for place in self._gazetteer:
            end = char_idx + len(place)
            if end <= L and text[char_idx:end] == place:
                feats[6] = 1.0
                break

        all_suffix = (self._STREET_SUFFIX_CHARS | self._BUILDING_SUFFIX_CHARS |
                      set(self._ADMIN_CHARS.keys()))
        for offset in range(-2, 3):
            ni = char_idx + offset
            if 0 <= ni < L and text[ni] in all_suffix:
                feats[7] = max(feats[7], 1.0 / (abs(offset) + 1))

        for offset in range(-3, 4):
            ni = char_idx + offset
            if 0 <= ni < L and (text[ni].isdigit() or
                                text[ni] in '零一二三四五六七八九十百千万'):
                feats[8] = max(feats[8], 1.0 / (abs(offset) + 1))

        if feats[0] > 0:       feats[9] = feats[0]
        elif feats[1] > 0:     feats[9] = 0.5
        elif feats[2] > 0:     feats[9] = 0.3

        if ch in '号楼栋层' and char_idx > 0:
            prev = text[char_idx - 1]
            if prev.isdigit() or prev in '零一二三四五六七八九十百千万':
                feats[10] = 1.0

        ws = max(0, char_idx - 3)
        we = min(L, char_idx + 4)
        window = text[ws:we]
        addr_count = sum(1 for c in window if c in all_suffix or c in self._DIRECTION_CHARS
                         or c.isdigit() or c in '零一二三四五六七八九十百千万')
        feats[11] = addr_count / len(window)

        return feats

    def _classify_char(self, text: str, char_idx: int) -> int:
        """字符地址信号分类 -> 整数类型索引 (0-7)"""
        ch = text[char_idx]
        L = len(text)

        if ch in self._ADMIN_CHARS:
            return 1
        if ch in self._STREET_CHARS or (char_idx + 1 < L and text[char_idx:char_idx+2] in ('大道', '大街', '胡同')):
            return 2
        if ch in self._BUILDING_CHARS:
            return 3
        if ch in self._AREA_CHARS:
            return 4
        if self._gazetteer and any(name in text[max(0, char_idx - 3):min(L, char_idx + 4)]
                                     for name in self._gazetteer if len(name) >= 2):
            return 5
        if ch.isdigit() or ch in '零一二三四五六七八九十百千万':
            for offset in range(1, 4):
                ni = char_idx + offset
                if ni < L and text[ni] in self._ALL_SUFFIX_CHARS:
                    return 6
            for offset in range(1, 4):
                ni = char_idx - offset
                if ni >= 0 and text[ni] in self._ALL_SUFFIX_CHARS:
                    return 6
        if ch in self._DIRECTION_CHARS:
            for offset in range(-2, 3):
                ni = char_idx + offset
                if 0 <= ni < L and ni != char_idx and text[ni] in self._ALL_SUFFIX_CHARS:
                    return 7
        return 0

    def get_gazetteer_word_vectors(self, text: str, max_seq_length: int,
                                  word_vector_client=None) -> list:
        """返回每个 token 的地名词向量（仅对地名库匹配成功的 token）
        用于增强地址实体的语义信号。
        Returns: List[List[float]], length = max_seq_length, each [embedding_dim]
            未匹配的 token 为全零向量
        """
        import torch
        dim = 300  # fastText 默认维度
        zero_vec = [0.0] * dim

        result = [zero_vec]  # position 0 = [CLS]
        L = len(text)

        for i in range(min(L, max_seq_length - 1)):
            ch = text[i]
            # 只在 token 被分类为索引 5（地名库匹配）时才返回词向量
            tag = self._classify_char(text, i)
            if tag == 5 and word_vector_client is not None:
                # 查找覆盖此位置的最长地名
                best_name = None
                best_len = 0
                for name in self._gazetteer:
                    nlen = len(name)
                    if nlen >= 2 and i + nlen <= L and text[i:i + nlen] == name:
                        if nlen > best_len:
                            best_name = name
                            best_len = nlen
                # 也检查后半部分匹配（token 在地名内部而非开头）
                if best_name is None:
                    for name in self._gazetteer:
                        nlen = len(name)
                        if nlen >= 2:
                            for offset in range(max(0, nlen - 4), nlen):
                                start = i - offset
                                if start >= 0 and start + nlen <= L and text[start:start + nlen] == name:
                                    best_name = name
                                    best_len = nlen
                                    break
                            if best_name is not None:
                                break

                if best_name and hasattr(word_vector_client, 'word_vectors'):
                    wv = word_vector_client.word_vectors.get(best_name)
                    if wv is not None:
                        result.append(wv.tolist())
                        continue

            result.append(zero_vec)

        while len(result) < max_seq_length:
            result.append(zero_vec)
        return result

    def get_knowledge_vectors(self, text: str, max_seq_length: int):
        """返回每个 token 的地址类型索引 (0-7)
        Returns: List[int], length = max_seq_length
        """
    def get_knowledge_vectors(self, text: str, max_seq_length: int):
        """返回每个 token 的地址类型索引 (0-7)
        Returns: List[int], length = max_seq_length
        """
        result = [0]
        for i in range(min(len(text), max_seq_length - 1)):
            result.append(self._classify_char(text, i))
        while len(result) < max_seq_length:
            result.append(0)
        return result

    def get_vocab_size(self) -> int:
        return 8

    def is_built(self) -> bool:
        return self._built

    @classmethod
    def build_from_train_file(cls, processed_dir: str, **kwargs):
        knowledge = cls(**kwargs)
        train_path = os.path.join(processed_dir, "train.json")
        if os.path.exists(train_path):
            import json
            with open(train_path, "r", encoding="utf-8") as f:
                samples = json.load(f)
            texts = [s["text"] for s in samples if "text" in s]
            knowledge.build_vocabulary(texts)
        return knowledge


# ============== Address 后处理规则 ==============

# 地址强特征后缀（可用于置信度增强）
_ADDRESS_STRONG_ENDINGS = re.compile(
    r'(?:路|街|巷|弄|大道|大街|胡同|里|号|楼|栋|单元|室|层|座|幢|'
    r'苑|园|小区|新村|花园|广场|大厦|中心|公寓|山庄|半岛|'
    r'省|市|区|县|镇|乡|村|街道)$'
)

# 地址开头特征（地名/方位 + 地址后缀）
_ADDRESS_START_PATTERNS = re.compile(
    r'(?:[\u4e00-\u9fff]{1,4}(?:省|市|区|县|镇|乡|村|街道|路|街|大道))'
)
_ADDRESS_PATTERN_CHARS = set(
    '省市区县镇乡村'
    '路街巷弄号楼栋层室座幢'
    '苑园小区新村花园广场大厦中心公寓山庄半岛'
    '东南西北中'
)
_SHORT_ADDRESS_NAMES = {
    '台湾', '香港', '澳门', '北京', '上海', '天津', '重庆',
    '南京', '广州', '深圳', '杭州', '成都', '武汉', '西安',
}

_SCENE_PATTERN_CHARS = set(
    '山水湖海江河岛湾港'
    '寺庙塔桥墓陵碑殿'
    '园林景区公园风景古迹'
    '峡谷峰岭崖潭泉瀑'
)
_SCENE_KEYWORDS = [
    '景区', '景点', '公园', '风景区',
    '古迹', '故居', '文物', '庄园',
    '湾', '海岸', '滩', '湾公园',
]
_SCENE_SUFFIXES = [
    '风景区', '景区', '公园', '遗址', '古迹',
    '故居', '博物馆', '纪念馆', '广场', '山庄',
]
_SCENE_EXTEND_CHARS = set('山湖河江海岛湾港寺庙塔桥陵碑殿园林泉瀑布谷峰崖')
_SCENE_NEGATIVE_ADDR_CHARS = set('路街巷号楼栋室座幢省市区县镇乡村')


def _entity_text(text, entity):
    """把 token 级实体坐标转成字符级文本片段。"""
    start, end = entity[0], entity[1]
    char_start = max(0, start - 1)
    char_end = min(len(text) - 1, end - 1)
    if char_start > char_end:
        return ''
    return text[char_start:char_end + 1]


def _scene_geo_class(geo_knowledge, name):
    if geo_knowledge is None or not geo_knowledge.is_built():
        return ''
    if hasattr(geo_knowledge, 'get_entity_class'):
        return geo_knowledge.get_entity_class(name) or ''
    classes = getattr(geo_knowledge, 'entity_classes', {})
    return classes.get(name, '')


def _geo_class_in_span(geo_knowledge, span_text, allowed_classes):
    if geo_knowledge is None or not geo_knowledge.is_built():
        return ''
    for length in range(min(len(span_text), 15), 1, -1):
        for start in range(0, len(span_text) - length + 1):
            name = span_text[start:start + length]
            if _scene_geo_class(geo_knowledge, name) in allowed_classes:
                return _scene_geo_class(geo_knowledge, name)
    return ''


def scene_confidence(text, entity, geo_knowledge=None):
    """计算 scene 实体规则/GeoNames 置信度。"""
    span_text = _entity_text(text, entity)
    if not span_text:
        return 0.0
    scene_chars = sum(1 for c in span_text if c in _SCENE_PATTERN_CHARS)
    score = scene_chars / len(span_text)
    for kw in _SCENE_KEYWORDS:
        if kw in span_text:
            score += 0.3
            break
    if geo_knowledge is not None and geo_knowledge.is_built():
        if _scene_geo_class(geo_knowledge, span_text) in ('S', 'T', 'H', 'L'):
            score += 0.4
        elif _geo_class_in_span(geo_knowledge, span_text, ('S', 'T', 'H', 'L')):
            score += 0.3
    return min(score, 1.0)


def postprocess_scene_entities(text, entities, id2entity, geo_knowledge=None,
                               add_missing=False, threshold=0.6, keep_threshold=0.0):
    """Scene 推理后处理：扩展后缀，并可选补入 GeoNames S/T/H/L 匹配。"""
    scene_id = None
    for eid, ename in id2entity.items():
        if ename == "scene":
            scene_id = eid
            break
    if scene_id is None:
        return entities

    result = []
    for start, end, etype in entities:
        if etype != "scene":
            result.append((start, end, etype))
            continue

        char_start = max(0, start - 1)
        char_end = min(len(text) - 1, end - 1)
        if char_start > char_end:
            result.append((start, end, etype))
            continue

        while char_end + 1 < len(text):
            extended = False
            for suffix in _SCENE_SUFFIXES:
                if text[char_end + 1:char_end + 1 + len(suffix)] == suffix:
                    char_end += len(suffix)
                    extended = True
                    break
            if not extended and text[char_end + 1] in _SCENE_EXTEND_CHARS:
                char_end += 1
                extended = True
            if not extended:
                break

        token_entity = (char_start + 1, char_end + 1, "scene")
        span_text = _entity_text(text, token_entity)
        conf = scene_confidence(text, token_entity, geo_knowledge)
        is_addr_like = any(c in span_text for c in _SCENE_NEGATIVE_ADDR_CHARS)
        if keep_threshold > 0 and conf < keep_threshold:
            continue
        if is_addr_like and conf < 0.5:
            continue
        if not is_addr_like or conf >= 0.5:
            result.append(token_entity)

    if add_missing and geo_knowledge is not None and hasattr(geo_knowledge, "find_scene_matches"):
        for char_start, char_end in geo_knowledge.find_scene_matches(text):
            candidate = (char_start + 1, char_end + 1, "scene")
            if any(not (candidate[1] < s or candidate[0] > e) for s, e, _ in result):
                continue
            if scene_confidence(text, candidate, geo_knowledge) >= threshold:
                result.append(candidate)
    return result


def postprocess_address_entities(text: str, entities: List[Tuple[int, int, str]],
                                  id2entity: Dict[int, str],
                                  geo_knowledge=None,
                                  threshold: float = 0.25) -> List[Tuple[int, int, str]]:
    """对 CRF 解码出的实体进行 address 专项后处理。

    规则:
    1. 地址实体应以路/街/号等结尾 → 未匹配则降置信（不删除，留给阈值过滤）
    2. 地址实体中包含数字+号/楼模式 → 增强边界到数字结束位置

    Args:
        text: 原始文本
        entities: [(start, end, entity_type), ...] token 级坐标
        id2entity: ID → 类型名映射

    Returns:
        修正后的实体列表
    """
    if not entities:
        return entities

    # 找到 address 类型 ID
    address_id = None
    for eid, ename in id2entity.items():
        if ename == "address":
            address_id = eid
            break
    if address_id is None:
        return entities

    result = []
    addr_entities = [e for e in entities if e[2] == "address"]
    non_addr = [e for e in entities if e[2] != "address"]

    # 规则 #1: 地址实体结束边界扩展（先转成字符坐标，再转回 token 坐标）
    for start, end, etype in addr_entities:
        char_start = max(0, start - 1)
        char_end = min(len(text) - 1, end - 1)
        if char_start > char_end:
            result.append((char_start + 1, char_end + 1, etype))
            continue
        entity_text = text[char_start:char_end + 1]

        # 如果实体后紧跟路/街/号/楼等后缀字符，扩展边界
        if char_end + 1 < len(text):
            next_char = text[char_end + 1]
            # 检查下一个字符是否是地址后缀的一部分
            extended = False
            for suffix in _ADDRESS_SUFFIXES:
                if text[char_end + 1:char_end + 1 + len(suffix)] == suffix:
                    char_end = char_end + len(suffix)
                    extended = True
                    break
            if not extended and next_char in "路街巷弄号楼栋层室座幢":
                char_end = char_end + 1

        # 规则 #2: 如果前面字符是数字，且当前实体是地址，吸收前面的数字
        while char_start > 0 and text[char_start - 1].isdigit():
            char_start -= 1

        token_start, token_end = char_start + 1, char_end + 1
        if address_confidence(text, (token_start, token_end, etype), geo_knowledge) >= threshold:
            result.append((token_start, token_end, etype))

    result.extend(non_addr)
    return result


def address_confidence(text, entity, geo_knowledge=None):
    """地址置信度：后缀、数字门牌、行政/街道字符和 GeoNames P/A 匹配。"""
    span_text = _entity_text(text, entity)
    if not span_text:
        return 0.0

    score = 0.0
    if _ADDRESS_STRONG_ENDINGS.search(span_text):
        score += 0.4
    if _ADDRESS_NUMBER_SUFFIX.search(span_text):
        score += 0.3
    pattern_hits = sum(1 for c in span_text if c in _ADDRESS_PATTERN_CHARS)
    if pattern_hits:
        score += min(0.3, pattern_hits / len(span_text) * 0.5)
    if span_text in _SHORT_ADDRESS_NAMES:
        score += 0.3

    if geo_knowledge is not None and geo_knowledge.is_built():
        if _scene_geo_class(geo_knowledge, span_text) in ('P', 'A'):
            score += 0.4
        elif _geo_class_in_span(geo_knowledge, span_text, ('P', 'A')):
            score += 0.3
    return min(score, 1.0)
