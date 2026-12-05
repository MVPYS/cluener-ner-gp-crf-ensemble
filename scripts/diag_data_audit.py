#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Step 1 管线诊断 — 数据口径审计

检查 raw CLUENER2020 与 processed 数据之间的差异：
1. 样本丢失（空标签被丢弃）
2. 实体丢失（max_span_length=20 过滤）
3. 长文本截断（max_seq_length=128 导致尾部实体丢失）
4. 各类型 gold 实体统计
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
MAX_SPAN = 20
MAX_SEQ = 128


def load_raw(path):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def iter_raw_entities(samples):
    for s in samples:
        label = s.get("label", {})
        for etype, ent_dict in label.items():
            if not isinstance(ent_dict, dict):
                continue
            for ent_text, positions in ent_dict.items():
                if not isinstance(positions, list):
                    continue
                for pos in positions:
                    if isinstance(pos, (list, tuple)) and len(pos) == 2:
                        yield s, etype, ent_text, pos


def main():
    for split in ["train", "dev"]:
        raw_path = os.path.join(RAW_DIR, f"{split}.json")
        proc_path = os.path.join(PROCESSED_DIR, f"{split}.json")
        raw = load_raw(raw_path)
        with open(proc_path, "r", encoding="utf-8") as f:
            proc = json.load(f)

        print("=" * 70)
        print(f"[{split}] raw 样本: {len(raw)} | processed 样本: {len(proc)}")

        # 1. 样本丢失原因
        dropped_samples = len(raw) - len(proc)
        raw_no_entity = sum(1 for s in raw if not s.get("label"))
        print(f"  样本差异: {dropped_samples} (其中 raw 空标签样本: {raw_no_entity})")

        # 2. 实体统计
        raw_entities = list(iter_raw_entities(raw))
        proc_entities = []
        for s in proc:
            proc_entities.extend(s.get("entities", []))

        by_type_raw = {}
        for _, etype, _, _ in raw_entities:
            by_type_raw[etype] = by_type_raw.get(etype, 0) + 1
        by_type_proc = {}
        for _, _, etype in proc_entities:
            by_type_proc[etype] = by_type_proc.get(etype, 0) + 1

        print(f"  raw 实体总数: {len(raw_entities)} | processed 实体总数: {len(proc_entities)}")

        # 3. 长实体 (>20) 丢弃
        long_entities = [(s["text"], etype, ent_text, pos)
                         for s, etype, ent_text, pos in raw_entities
                         if pos[1] - pos[0] + 1 > MAX_SPAN]
        print(f"  被 max_span_length={MAX_SPAN} 丢弃的长实体: {len(long_entities)}")
        for text, etype, ent_text, pos in long_entities[:10]:
            print(f"    - [{etype}] {ent_text!r} len={pos[1]-pos[0]+1} in {text[:30]!r}")

        # 4. 长文本截断: 实体 end 超出 max_seq_length-2
        trunc = []
        for s, etype, ent_text, pos in raw_entities:
            if pos[1] + 1 >= MAX_SEQ - 1:  # tok_end = end+1 >= 127 会被 dataset 丢弃
                trunc.append((s["text"], etype, ent_text, pos))
        print(f"  被 max_seq_length={MAX_SEQ} 截断丢弃的尾部实体: {len(trunc)}")
        for text, etype, ent_text, pos in trunc[:10]:
            print(f"    - [{etype}] {ent_text!r} @[{pos}] in {text[:40]!r}")

        # 5. 类型分布对比
        print("  各类型 gold 实体数 (raw -> processed):")
        all_types = sorted(set(by_type_raw) | set(by_type_proc))
        for t in all_types:
            r = by_type_raw.get(t, 0)
            p = by_type_proc.get(t, 0)
            flag = "" if r == p else f"  <-- 差 {r - p}"
            print(f"    {t:15s}: {r:5d} -> {p:5d}{flag}")

    print("=" * 70)
    print("审计完成")


if __name__ == "__main__":
    main()
