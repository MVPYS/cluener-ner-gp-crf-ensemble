# -*- coding: utf-8 -*-
"""第 0 步配置：干净 CRF 的 fp32 对照（单变量）

与 config_large_clean_crf.yaml 的唯一差异：
  - fp16: false（原配置缺键 → 默认 True）
  - seed: 42（原配置为 700）
  - output_dir / log_dir 指向独立目录 outputs/crf_char/seed42_fp32
其余键（lr 2e-5、batch 4×8=32、20 epochs、patience 8、eval_steps 100）逐项保持不变。
"""
import os

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
src = os.path.join(CFG, "config_large_clean_crf.yaml")
dst = os.path.join(CFG, "config_large_clean_crf_fp32.yaml")

t = open(src, encoding="utf-8").read()

assert 'output_dir: "outputs/diag_clean_large"' in t
assert 'log_dir: "outputs/diag_clean_large/logs"' in t
assert "seed: 700" in t
assert "fp16" not in t, "原配置不应已有 fp16 键"

t = t.replace('output_dir: "outputs/diag_clean_large"', 'output_dir: "outputs/crf_char/seed42_fp32"')
t = t.replace('log_dir: "outputs/diag_clean_large/logs"', 'log_dir: "outputs/crf_char/seed42_fp32/logs"')
t = t.replace("seed: 700", "seed: 42")
t = t.replace('num_epochs: 20', 'num_epochs: 20\nfp16: false                       # 第 0 步：唯一变量（原配置缺键 → 默认 True）')

open(dst, "w", encoding="utf-8").write(t)

import yaml
c = yaml.safe_load(open(dst, encoding="utf-8"))
tr = c["training"]
print({k: tr.get(k) for k in ("output_dir", "log_dir", "seed", "fp16", "encoder_lr",
                              "other_lr", "num_epochs", "train_batch_size",
                              "gradient_accumulation_steps", "early_stopping_patience", "eval_steps")})
