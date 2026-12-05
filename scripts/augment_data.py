"""弱实体类型数据增强

生成 address/scene 模板化样本，来源：
- Gazetteer: data/dictionaries/china_counties.txt
- GeoNames: data/processed/geonames_cache.json

用法:
    python scripts/augment_data.py
    生成 data/processed/train_augmented.json
"""
import json
import os
import random
import sys
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
DATA_DIR = os.path.join(BASE_DIR, "data")
INPUT = os.path.join(PROCESSED_DIR, "train.json")
OUTPUT = os.path.join(PROCESSED_DIR, "train_augmented.json")
COUNTIES_PATH = os.path.join(DATA_DIR, "dictionaries", "china_counties.txt")
GEONAMES_CACHE = os.path.join(PROCESSED_DIR, "geonames_cache.json")

TARGET_WEAK_SAMPLES = 4000
MAX_SEQ_LENGTH = 128

random.seed(42)

REPLACEMENTS = {
    "scene": [
        "故宫", "长城", "颐和园", "天坛", "西湖", "黄山", "泰山",
        "兵马俑", "张家界", "九寨沟", "峨眉山", "鼓浪屿", "外滩",
        "东方明珠", "大雁塔", "黄鹤楼", "滕王阁", "岳阳楼",
    ],
    "address": [
        "北京朝阳区", "上海浦东新区", "广州天河区", "深圳南山区",
        "杭州西湖区", "南京鼓楼区", "成都武侯区", "武汉洪山区",
        "西安雁塔区", "重庆渝中区", "长沙岳麓区", "苏州姑苏区",
    ],
}

ADDRESS_FEATURE_TYPES = {"居民点/城市/村镇", "行政区/国家/省份"}
SCENE_FEATURE_TYPES = {
    "公园/保护区/区域",
    "河流/湖泊/海洋",
    "山峰/山丘/山口",
    "景点/建筑/设施",
}
SCENE_MARKERS = set(
    "山水湖海江河岛湾港"
    "寺庙塔桥墓陵碑殿"
    "园林景区公园风景古迹"
    "峡谷峰岭崖潭泉瀑"
)
SCENE_SUFFIXES = ["风景区", "景区", "公园", "遗址", "古迹", "博物馆", "纪念馆"]

ADDRESS_STREETS = [
    "中关村南大街", "人民路", "解放路", "建设路", "中山路", "东风路",
    "南京路", "朝阳路", "学院路", "和平路", "文化路", "黄河路",
    "长江路", "高新大道", "世纪大道", "滨河路", "工业大道", "青年路",
    "北京路", "上海路", "深圳路", "广州路", "杭州路", "南京东路",
]
ADDRESS_STREET_SUFFIXES = ["路", "街", "巷", "大道", "大街", "胡同"]
ADDRESS_UNITS = ["", "", "", "号", "号楼", "栋", "单元", "层", "室"]

ADDRESS_CONTEXTS = [
    "我的收货地址是{ent}。",
    "公司位于{ent}。",
    "请把快递送到{ent}。",
    "{ent}附近有一家便利店。",
    "他住在{ent}。",
    "从{ent}出发需要二十分钟。",
    "导航到{ent}即可。",
]
SCENE_CONTEXTS = [
    "周末我们去了{ent}。",
    "{ent}是当地著名的景点。",
    "游客在{ent}拍照留念。",
    "去{ent}需要坐一个小时的车。",
    "{ent}的风景非常漂亮。",
    "明天准备游览{ent}。",
    "导游带我们参观了{ent}。",
]


def _load_counties():
    if not os.path.exists(COUNTIES_PATH):
        return []
    with open(COUNTIES_PATH, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def _load_geonames():
    if not os.path.exists(GEONAMES_CACHE):
        print("未找到 GeoNames 缓存，跳过 GeoNames 候选")
        return {}
    with open(GEONAMES_CACHE, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_geo_candidates(data):
    attrs = data.get("entity_attrs", {}) if isinstance(data, dict) else {}
    address_names = []
    scene_names = []
    for name, pairs in attrs.items():
        feature_type = dict(pairs).get("feature_type", "")
        if feature_type in ADDRESS_FEATURE_TYPES and 2 <= len(name) <= 10:
            address_names.append(name)
        elif feature_type in SCENE_FEATURE_TYPES and 2 <= len(name) <= 12:
            if any(ch in name for ch in SCENE_MARKERS):
                scene_names.append(name)
    random.shuffle(address_names)
    random.shuffle(scene_names)
    return address_names[:2000], scene_names[:2000]


def _random_address(counties, geo_addresses):
    if random.random() < 0.7 and counties:
        county = random.choice(counties)
        street = random.choice(ADDRESS_STREETS)
        street_suffix = random.choice(ADDRESS_STREET_SUFFIXES)
        number = random.choice(["", str(random.randint(1, 300)), str(random.randint(1, 300)) + "号"])
        unit = random.choice(ADDRESS_UNITS)
        parts = [county, street, street_suffix]
        if number:
            parts.append(number)
        if unit:
            parts.append(unit)
        return "".join(parts)
    return random.choice(geo_addresses) if geo_addresses else random.choice(REPLACEMENTS["address"])


def _random_scene(scene_candidates):
    if scene_candidates and random.random() < 0.9:
        name = random.choice(scene_candidates)
        if not any(suffix in name for suffix in SCENE_SUFFIXES) and random.random() < 0.25:
            name = name + random.choice(["风景区", "景区", "公园", "遗址"])
        return name
    return random.choice(REPLACEMENTS["scene"])


def _replace_entity(sample, start, end, etype, replacement):
    text = sample["text"]
    if start < 0 or end >= len(text) or start > end:
        return None
    if replacement == text[start:end + 1]:
        return None

    delta = len(replacement) - (end - start + 1)
    new_text = text[:start] + replacement + text[end + 1:]
    new_entities = []
    for es, ee, et in sample.get("entities", []):
        if es == start and ee == end and et == etype:
            new_entities.append([start, start + len(replacement) - 1, et])
        elif ee < start:
            new_entities.append([es, ee, et])
        elif es > end:
            new_entities.append([es + delta, ee + delta, et])

    return {
        "tokens": list(new_text),
        "entities": new_entities,
        "text": new_text,
    }


def _make_standalone(etype, entity_text, context_templates):
    text = random.choice(context_templates).format(ent=entity_text)
    start = text.index(entity_text)
    end = start + len(entity_text) - 1
    return {
        "tokens": list(text),
        "entities": [[start, end, etype]],
        "text": text,
    }


def main():
    with open(INPUT, "r", encoding="utf-8") as f:
        samples = json.load(f)

    counties = _load_counties()
    geo_data = _load_geonames()
    geo_addresses, geo_scenes = _build_geo_candidates(geo_data)
    scene_candidates = list(dict.fromkeys(REPLACEMENTS["scene"] + geo_scenes))
    print(f"Gazetteer 县区: {len(counties)}")
    print(f"GeoNames 地址候选: {len(geo_addresses)}, scene 候选: {len(geo_scenes)}")

    augmented = []
    seen_texts = {s["text"] for s in samples}

    for sample in samples:
        if len(augmented) >= TARGET_WEAK_SAMPLES:
            break
        for start, end, etype in sample.get("entities", []):
            if etype not in ("address", "scene"):
                continue
            if len(augmented) >= TARGET_WEAK_SAMPLES:
                break
            replacement = (
                _random_address(counties, geo_addresses)
                if etype == "address"
                else _random_scene(scene_candidates)
            )
            new_sample = _replace_entity(sample, start, end, etype, replacement)
            if new_sample is None or new_sample["text"] in seen_texts:
                continue
            if len(new_sample["text"]) > MAX_SEQ_LENGTH:
                continue
            augmented.append(new_sample)
            seen_texts.add(new_sample["text"])

    while len(augmented) < TARGET_WEAK_SAMPLES:
        etype = random.choice(["address", "scene"])
        entity_text = (
            _random_address(counties, geo_addresses)
            if etype == "address"
            else _random_scene(scene_candidates)
        )
        contexts = ADDRESS_CONTEXTS if etype == "address" else SCENE_CONTEXTS
        new_sample = _make_standalone(etype, entity_text, contexts)
        if new_sample["text"] in seen_texts or len(new_sample["text"]) > MAX_SEQ_LENGTH:
            continue
        augmented.append(new_sample)
        seen_texts.add(new_sample["text"])

    all_samples = samples + augmented
    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(all_samples, f, ensure_ascii=False, indent=2)

    type_counts = Counter()
    for s in augmented:
        for _, _, et in s.get("entities", []):
            type_counts[et] += 1

    print(f"原始样本: {len(samples)}")
    print(f"增强样本: {len(augmented)}")
    print(f"合并总计: {len(all_samples)}")
    print(f"增强类型分布: {dict(type_counts)}")
    print(f"输出: {OUTPUT}")
    print("\n增强示例（前 3 条）:")
    for sample in augmented[:3]:
        print(f"  {sample['text'][:60]}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()
