# -*- coding: utf-8 -*-
"""生成硬负例训练配置（在配方栈配置上加入 hard_neg_weight / 路径）"""
import os

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
src = os.path.join(CFG, "config_large_globalpointer_w03_recipe.yaml")
dst = os.path.join(CFG, "config_large_globalpointer_w03_recipe_neg.yaml")

t = open(src, encoding="utf-8").read()
t = t.replace("outputs/gp_char/seed42_recipe", "outputs/gp_char/seed42_recipe_neg")
anchor = "  llrd_decay: 0.95          # 编码器分层学习率衰减（1.0 关闭）"
assert anchor in t
t = t.replace(anchor, anchor + """
  # === 标注策略蒸馏：高共识负例（train 挖 + surface 标注率过滤） ===
  hard_neg_weight: 0.3
  hard_negatives_path: "outputs/ensemble/train_hard_negatives.json"
""")
open(dst, "w", encoding="utf-8").write(t)

import yaml
c = yaml.safe_load(open(dst, encoding="utf-8"))
print({k: c["training"][k] for k in ("hard_neg_weight", "hard_negatives_path", "output_dir")})
