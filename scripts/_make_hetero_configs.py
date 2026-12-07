# -*- coding: utf-8 -*-
"""生成异构编码器配置（与 w03 五通道配置唯一差异 = 编码器路径）"""
import os

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
SRC = os.path.join(CFG, "config_large_globalpointer_full5_w03.yaml")

TARGETS = [
    ("config_large_globalpointer_macbert_w03.yaml", "data/models/chinese-macbert-large",
     "outputs/gp_char/macbert_w03", "MacBERT-large"),
    ("config_large_globalpointer_electra_w03.yaml", "data/models/chinese-electra-large-discriminator",
     "outputs/gp_char/electra_w03", "ELECTRA-large(discriminator)"),
]

for dst_name, path, out_dir, label in TARGETS:
    t = open(SRC, encoding="utf-8").read()
    t = t.replace('encoder_name: "data/models/chinese-roberta-wwm-ext-large"',
                  f'encoder_name: "{path}"')
    t = t.replace('local_model_path: "data/models/chinese-roberta-wwm-ext-large"',
                  f'local_model_path: "{path}"')
    t = t.replace("outputs/gp_char/seed42_full5_w03", out_dir)
    t = t.replace("# 知识增强 GlobalPointer：完整五通道（词向量 + HowNet + Gazetteer + GeoNames + OpenConcepts）",
                  f"# 异构编码器实验：{label} + 五通道（词向量 w=0.3），与 w03 配置唯一差异 = 编码器")
    dst = os.path.join(CFG, dst_name)
    open(dst, "w", encoding="utf-8").write(t)

import yaml
for dst_name, path, out_dir, label in TARGETS:
    c = yaml.safe_load(open(os.path.join(CFG, dst_name), encoding="utf-8"))
    print(f"{dst_name}: encoder={c['model']['local_model_path']} hidden={c['model']['hidden_size']} "
          f"out={c['training']['output_dir']} w_weight={c['model'].get('word_vector_weight')}")
