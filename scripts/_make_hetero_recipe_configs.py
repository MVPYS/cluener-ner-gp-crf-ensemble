# -*- coding: utf-8 -*-
"""生成 MacBERT / ELECTRA 的 recipe 配置（异构编码器 + FGM/R-Drop/EMA）"""
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(ROOT, "config")
SRC = os.path.join(CFG, "config_large_globalpointer_w03_recipe.yaml")

TARGETS = [
    ("config_large_globalpointer_macbert_recipe.yaml",
     "data/models/chinese-macbert-large", "outputs/gp_char/macbert_recipe", "MacBERT-large"),
    ("config_large_globalpointer_electra_recipe.yaml",
     "data/models/chinese-electra-large-discriminator",
     "outputs/gp_char/electra_recipe", "ELECTRA-large(discriminator)"),
]

t = open(SRC, encoding="utf-8").read()
for dst_name, path, out_dir, label in TARGETS:
    t2 = t.replace('encoder_name: "data/models/chinese-roberta-wwm-ext-large"', f'encoder_name: "{path}"')
    t2 = t2.replace('local_model_path: "data/models/chinese-roberta-wwm-ext-large"', f'local_model_path: "{path}"')
    t2 = t2.replace('output_dir: "outputs/gp_char/seed42_recipe"', f'output_dir: "{out_dir}"')
    t2 = t2.replace('log_dir: "outputs/gp_char/seed42_recipe/logs"', f'log_dir: "{out_dir}/logs"')
    open(os.path.join(CFG, dst_name), "w", encoding="utf-8").write(t2)
    c = yaml.safe_load(open(os.path.join(CFG, dst_name), encoding="utf-8"))
    print(f"{dst_name}: encoder={c['model']['local_model_path']} out={c['training']['output_dir']} "
          f"fgm={c['training'].get('fgm_epsilon')} rdrop={c['training'].get('rdrop_weight')} "
          f"ema={c['training'].get('ema_decay')}")
