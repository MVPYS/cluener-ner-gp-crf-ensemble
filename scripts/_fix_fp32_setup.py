# -*- coding: utf-8 -*-
"""重建 fp32 配置（正确缩进）+ 单独修改 trainer fp16 默认值"""
import os
import yaml

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(BASE, "config")

# ---------- 1) fp32 配置
src = os.path.join(CFG, "config_large_clean_crf.yaml")
dst = os.path.join(CFG, "config_large_clean_crf_fp32.yaml")
t = open(src, encoding="utf-8").read()

assert 'output_dir: "outputs/diag_clean_large"' in t
assert "seed: 700" in t
t = t.replace('output_dir: "outputs/diag_clean_large"', 'output_dir: "outputs/crf_char/seed42_fp32"')
t = t.replace('log_dir: "outputs/diag_clean_large/logs"', 'log_dir: "outputs/crf_char/seed42_fp32/logs"')
t = t.replace("seed: 700", "seed: 42")

# 在 training 块内插入 fp16（保持两空格缩进）
assert "  num_epochs: 20" in t
t = t.replace("  num_epochs: 20",
              "  num_epochs: 20\n  fp16: false   # 第 0 步唯一变量（原配置缺键 → 默认 True）", 1)
open(dst, "w", encoding="utf-8").write(t)

c = yaml.safe_load(open(dst, encoding="utf-8"))
tr = c["training"]
print("fp32 config OK:", {k: tr.get(k) for k in
                         ("output_dir", "log_dir", "seed", "fp16", "encoder_lr", "other_lr",
                          "num_epochs", "train_batch_size", "gradient_accumulation_steps",
                          "early_stopping_patience", "eval_steps")})

# ---------- 2) trainer 默认值（仅此一行）
p = os.path.join(BASE, "src", "training", "trainer.py")
t2 = open(p, encoding="utf-8").read()
old = 'self.tc.get("fp16", True)'
new = 'self.tc.get("fp16", False)'
assert old in t2, "trainer 默认值行未找到"
t2 = t2.replace(old, new)
open(p, "w", encoding="utf-8").write(t2)
print("trainer default fp16 -> False")
