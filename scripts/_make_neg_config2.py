# -*- coding: utf-8 -*-
"""生成硬负例训练配置（ASCII 锚点，避免注释乱码影响匹配）"""
import os

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
src = os.path.join(CFG, "config_large_globalpointer_w03_recipe.yaml")
dst = os.path.join(CFG, "config_large_globalpointer_w03_recipe_neg.yaml")

t = open(src, encoding="utf-8").read()
assert 'output_dir: "outputs/gp_char/seed42_recipe"' in t
t = t.replace('output_dir: "outputs/gp_char/seed42_recipe"',
              'output_dir: "outputs/gp_char/seed42_recipe_neg"')
t = t.replace('log_dir: "outputs/gp_char/seed42_recipe/logs"',
              'log_dir: "outputs/gp_char/seed42_recipe_neg/logs"')

extra = '''
  # === annotation-policy distillation (hard negatives mined from train) ===
  hard_neg_weight: 0.3
  hard_negatives_path: "outputs/ensemble/train_hard_negatives.json"

data:'''
assert "\ndata:" in t
t = t.replace("\ndata:", extra, 1)
open(dst, "w", encoding="utf-8").write(t)

import yaml
c = yaml.safe_load(open(dst, encoding="utf-8"))
print({k: c["training"][k] for k in ("hard_neg_weight", "hard_negatives_path", "output_dir")})
