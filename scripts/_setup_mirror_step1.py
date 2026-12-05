# -*- coding: utf-8 -*-
"""第 1 步准备：
1) trainer 支持 save_final: 训练结束时保存 final_model.pt（官方基线取最终 checkpoint）
2) 生成镜像配置：fp32 + 4 epochs + 无早停 + 仅保存 final（seed 42，独立目录）
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------- 1) trainer: 训练结束保存 final
p = os.path.join(BASE, "src", "training", "trainer.py")
t = open(p, encoding="utf-8").read()

old = '''        logger.info("训练完成! 最佳 F1: %.4f", self.best_f1)'''
new = '''        if self.tc.get("save_final", False):
            torch.save(
                {
                    "model_state_dict": {k: v.detach().clone()
                                         for k, v in self.model.state_dict().items()},
                    "config": self.config,
                    "best_f1": self.best_f1,
                    "epochs_done": self.tc.get("num_epochs", 0),
                },
                os.path.join(output_dir, "final_model.pt"),
            )
            logger.info("最终 checkpoint 已保存: %s", os.path.join(output_dir, "final_model.pt"))
        logger.info("训练完成! 最佳 F1: %.4f", self.best_f1)'''

assert old in t, "trainer 结束行未匹配"
t = t.replace(old, new)
open(p, "w", encoding="utf-8").write(t)
print("trainer patched: save_final")

# ---------- 2) 镜像配置
CFG = os.path.join(BASE, "config")
src = os.path.join(CFG, "config_large_clean_crf_fp32.yaml")
dst = os.path.join(CFG, "config_large_clean_crf_fp32_final4.yaml")
t2 = open(src, encoding="utf-8").read()

assert "  num_epochs: 20" in t2
assert "  early_stopping_patience: 8" in t2
t2 = t2.replace('output_dir: "outputs/crf_char/seed42_fp32"',
                'output_dir: "outputs/crf_char/seed42_fp32_final4"')
t2 = t2.replace('log_dir: "outputs/crf_char/seed42_fp32/logs"',
                'log_dir: "outputs/crf_char/seed42_fp32_final4/logs"')
t2 = t2.replace("  num_epochs: 20", "  num_epochs: 4        # 官方 tf 配方：固定 4 epochs")
t2 = t2.replace("  early_stopping_patience: 8",
                "  early_stopping_patience: 0      # 关闭早停（官方按固定 epoch 数）")
t2 = t2.replace("  fp16: false   # 第 0 步唯一变量（原配置缺键 → 默认 True）",
                "  fp16: false\n  save_final: true                 # 第 1 步：取最终 checkpoint（非 best）")
open(dst, "w", encoding="utf-8").write(t2)

import yaml
c = yaml.safe_load(open(dst, encoding="utf-8"))
tr = c["training"]
print("mirror config:", {k: tr.get(k) for k in
                       ("output_dir", "seed", "fp16", "save_final", "num_epochs",
                        "early_stopping_patience", "encoder_lr", "train_batch_size",
                        "gradient_accumulation_steps")})
