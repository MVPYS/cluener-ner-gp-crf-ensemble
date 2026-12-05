"""
CLUENER2020 数据预处理
原始 JSONL 格式 → 嵌套实体 Span 标注格式
"""
import json
import os
import logging
from typing import Optional, Dict

logger = logging.getLogger(__name__)


class CLUENER2020Preprocessor:
    """
    CLUENER2020 数据预处理器

    输入格式 (JSONL, 每行一个 JSON):
    {"text": "...", "label": {"organization": {"北京大学": [[0, 3]]}, "name": {"张三": [[4, 5]]}}}

    10 种实体类型: address, book, company, game, government, movie, name, organization, position, scene

    输出格式:
    {"tokens": ["北","京","大","学"], "entities": [[0, 3, "organization"], ...], "text": "北京大学..."}
    """

    ENTITY_NAME_MAP = {
        "address": "address", "book": "book", "company": "company",
        "game": "game", "government": "government", "movie": "movie",
        "name": "name", "organization": "organization",
        "position": "position", "scene": "scene",
    }

    def __init__(self, data_dir: str, processed_dir: str, max_span_length: int = 50):
        # 注: CLUENER2020 最长实体 44 字，50 可保证全量保留（原默认 20 曾丢弃
        # train 47 条 / dev 5 条样本与 110/12 个实体，见 scripts/diag_data_audit.py）
        self.data_dir = data_dir
        self.processed_dir = processed_dir
        self.max_span_length = max_span_length
        os.makedirs(processed_dir, exist_ok=True)

    def process_sample(self, sample: Dict) -> Optional[Dict]:
        text = sample.get("text", "")
        label = sample.get("label", {})
        if not text or not label:
            return None

        processed_entities = []
        for entity_type, entity_dict in label.items():
            mapped_type = self.ENTITY_NAME_MAP.get(entity_type, entity_type)
            if not isinstance(entity_dict, dict):
                continue
            for ent_text, positions in entity_dict.items():
                if not isinstance(positions, list):
                    continue
                for pos in positions:
                    if not isinstance(pos, (list, tuple)) or len(pos) != 2:
                        continue
                    start, end = pos
                    if not isinstance(start, int) or not isinstance(end, int):
                        continue
                    if end >= len(text):
                        continue
                    if end - start + 1 > self.max_span_length:
                        continue
                    processed_entities.append([start, end, mapped_type])

        if not processed_entities:
            return None
        return {"tokens": list(text), "entities": processed_entities, "text": text}

    def process_file(self, input_path: str, output_path: str) -> int:
        samples = []
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        sample = json.loads(line)
                        result = self.process_sample(sample)
                        if result:
                            samples.append(result)
                    except json.JSONDecodeError:
                        logger.warning(f"JSON 解析失败 (跳过): {line[:50]}")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(samples, f, ensure_ascii=False, indent=2)
        logger.info(f"处理完成: {os.path.basename(input_path)} -> {os.path.basename(output_path)} ({len(samples)} 样本)")
        return len(samples)

    def process_all(self):
        total = 0
        for split in ["train", "dev", "test"]:
            input_file = os.path.join(self.data_dir, f"{split}.json")
            output_file = os.path.join(self.processed_dir, f"{split}.json")
            if os.path.exists(input_file):
                total += self.process_file(input_file, output_file)
            else:
                logger.warning(f"输入文件不存在: {input_file}")
        logger.info(f"预处理完成, 共 {total} 样本")
        return total

    def create_sample_data(self, output_dir: str):
        samples = [
            {"text": "浙商银行企业信贷部叶老桂博士从另一个角度对五道门槛进行了解读。", "entities": [[0, 3, "company"], [9, 11, "name"], [12, 13, "position"]]},
            {"text": "叶老桂博士浙江大学计算机学院教授", "entities": [[0, 2, "name"], [3, 4, "position"], [5, 8, "organization"], [9, 12, "organization"], [5, 12, "organization"]]},
            {"text": "经环球时报记者调查发现周口市交警支队的说法有诸多可疑之处。", "entities": [[2, 5, "organization"], [8, 11, "position"], [12, 17, "government"]]},
            {"text": "阿里巴巴集团董事局主席马云出席世界互联网大会并发表演讲", "entities": [[0, 5, "company"], [6, 11, "position"], [12, 13, "name"], [14, 20, "organization"]]},
            {"text": "阿里巴巴董事局主席马云和腾讯CEO马化腾共同出席", "entities": [[0, 3, "company"], [4, 9, "position"], [10, 11, "name"], [12, 13, "company"], [14, 16, "position"], [17, 19, "name"]]},
            {"text": "我去看了红海行动这部电影真的很好看", "entities": [[5, 8, "movie"]]},
            {"text": "长城是北京最著名的景点之一", "entities": [[0, 1, "scene"], [2, 3, "address"]]},
            {"text": "王者荣耀是一款非常流行的手机游戏", "entities": [[0, 3, "game"]]},
            {"text": "三体这本书我已经读了三遍", "entities": [[0, 1, "book"]]},
            {"text": "腾讯公司董事局主席马化腾", "entities": [[0, 1, "company"], [2, 7, "position"], [8, 10, "name"]]},
        ]
        os.makedirs(output_dir, exist_ok=True)
        for split in ["train", "dev", "test"]:
            output_file = os.path.join(output_dir, f"{split}.json")
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(samples, f, ensure_ascii=False, indent=2)
            logger.info(f"示例数据已创建: {os.path.basename(output_file)} ({len(samples)} 样本)")
        return samples
