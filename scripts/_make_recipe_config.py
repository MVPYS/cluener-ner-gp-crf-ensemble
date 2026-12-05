# -*- coding: utf-8 -*-
"""生成配方栈配置（GP w03 + FGM/R-Drop/EMA/LLRD）"""
import os

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
src = os.path.join(CFG, "config_large_globalpointer_full5_w03.yaml")
dst = os.path.join(CFG, "config_large_globalpointer_w03_recipe.yaml")

t = open(src, encoding="utf-8").read()
t = t.replace("outputs/gp_char/seed42_full5_w03", "outputs/gp_char/seed42_recipe")
t = t.replace("# 知识增强 GlobalPointer：完整五通道（词向量 + HowNet + Gazetteer + GeoNames + OpenConcepts）",
              "# 知识增强 GlobalPointer + 训练配方栈（FGM 对抗 / R-Drop / EMA / LLRD / 可选 multi-sample dropout）")

recipe = """
  # === 训练配方栈（2026-11-29） ===
  fgm_epsilon: 0.5          # FGM 词嵌入扰动强度（0 关闭）
  fgm_start_epoch: 2        # 从第 3 个 epoch 起启用
  rdrop_weight: 0.5         # R-Drop 双向 KL 权重（0 关闭）
  ms_dropout_k: 1           # multi-sample dropout 次数（1 = 关闭）
  ema_decay: 0.999          # 参数 EMA 衰减（0 关闭）
  ema_start_f1: 0.5         # dev F1 超过该值后开始 EMA
  llrd_decay: 0.95          # 编码器分层学习率衰减（1.0 关闭）
"""
anchor = "  knowledge_warmup_epochs" if "knowledge_warmup_epochs" in t else "  warmup_ratio"
idx = t.index(anchor)
t = t[:idx] + recipe.lstrip("\n") + t[idx:]
open(dst, "w", encoding="utf-8").write(t)

import yaml
c = yaml.safe_load(open(dst, encoding="utf-8"))
print("config:", dst)
print({k: c["training"][k] for k in ("fgm_epsilon", "fgm_start_epoch", "rdrop_weight",
                                     "ms_dropout_k", "ema_decay", "llrd_decay", "output_dir")})
