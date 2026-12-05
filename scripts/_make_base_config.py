# -*- coding: utf-8 -*-
"""生成异构编码器（chinese-roberta-wwm-ext, 768d）GP + 五通道 w03 配置"""
import os

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
src = os.path.join(CFG, "config_large_globalpointer_full5_w03.yaml")
dst = os.path.join(CFG, "config_large_globalpointer_full5_w03_base.yaml")

t = open(src, encoding="utf-8").read()
t = t.replace('encoder_name: "data/models/chinese-roberta-wwm-ext-large"',
              'encoder_name: "data/models/chinese-roberta-wwm-ext"')
t = t.replace('local_model_path: "data/models/chinese-roberta-wwm-ext-large"',
              'local_model_path: "data/models/chinese-roberta-wwm-ext"')
t = t.replace('hidden_size: 1024', 'hidden_size: 768')
t = t.replace('outputs/gp_char/seed42_full5_w03', 'outputs/gp_char/seed42_base_w03')
t = t.replace('# 知识增强 GlobalPointer：完整五通道（词向量 + HowNet + Gazetteer + GeoNames + OpenConcepts）',
              '# 异构编码器实验：chinese-roberta-wwm-ext (768d) + 完整五通道（词向量 w=0.3）')
open(dst, "w", encoding="utf-8").write(t)

import yaml
c = yaml.safe_load(open(dst, encoding="utf-8"))
print("encoder:", c["model"]["local_model_path"], "hidden:", c["model"]["hidden_size"],
      "output:", c["training"]["output_dir"], "w_weight:", c["model"].get("word_vector_weight"))
