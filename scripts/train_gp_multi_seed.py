#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GlobalPointer 多 seed 训练（串行，跳过已完成 seed）
用法（一条命令训 4 个 seed）:
  python scripts\\train_gp_multi_seed.py --config config\\config_large_globalpointer.yaml ^
         --seeds 42 43 44 45 --epochs 20
说明:
  - 每个 seed 输出到 --output-prefix 指定的目录（默认 outputs/gp_char/seed{seed}）
  - 若该目录已存在 best_model.pt 则自动跳过
  - --evaluate: 全部训完后对每个 seed 的 best 做正式评估
  - 2026-11-27 起训练只保存 best_model.pt，不再产出 final_model.pt / checkpoint-latest.pt（不支持续训）
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="config/config_large_globalpointer.yaml")
parser.add_argument("--seeds", nargs="+", type=int, required=True)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--output-prefix", type=str, default="outputs/gp_char/seed")
parser.add_argument("--skip-existing", action="store_true", default=True)
parser.add_argument("--resume", action="store_true", default=True, help="存在 latest 时断点续训")
parser.add_argument("--evaluate", action="store_true", help="训完后正式评估每个 seed")
parser.add_argument("--threshold", type=float, default=0.0)
parser.add_argument("--no-knowledge", action="store_true", help="透传给训练脚本，禁用知识增强（干净基线）")
parser.add_argument("--augment-multiplier", type=float, default=0.0, help="透传训练集内存增强倍数")
args = parser.parse_args()

python = sys.executable
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

results = {}
for seed in args.seeds:
    out_dir = f"{args.output_prefix}{seed}"
    best_path = os.path.join(out_dir, "best_model.pt")
    # 注(2026-11-27): 训练只产出 best_model.pt（不再有 final_model / checkpoint-latest）
    if args.skip_existing and os.path.exists(best_path):
        print(f"[seed {seed}] 已完成，跳过（{out_dir}）")
        results[seed] = "skipped"
        continue

    cmd = [python, os.path.join(root, "scripts", "train_globalpointer.py"),
           "--config", args.config, "--seed", str(seed),
           "--output-dir", out_dir, "--epochs", str(args.epochs)]
    if args.no_knowledge:
        cmd.append("--no-knowledge")
    if args.augment_multiplier and args.augment_multiplier > 0:
        cmd += ["--augment-multiplier", str(args.augment_multiplier)]
    print(f"[seed {seed}] 开始训练 -> {out_dir}")
    code = subprocess.call(cmd, cwd=root)
    if code != 0:
        print(f"[seed {seed}] 训练退出码 {code}")
        results[seed] = f"exit-{code}"
        continue

    # 正式评估
    if args.evaluate:
        eval_cmd = [python, os.path.join(root, "scripts", "evaluate_globalpointer.py"),
                    "--config", args.config, "--checkpoint", best_path,
                    "--threshold", str(args.threshold),
                    "--output", os.path.join(out_dir, "result.json")]
        subprocess.call(eval_cmd, cwd=root)
        results[seed] = out_dir
    else:
        results[seed] = out_dir

print("\n===== 多 seed 训练汇总 =====")
for seed, r in results.items():
    print(f"seed {seed}: {r}")
print("全部完成。集成评估命令示例:")
print("  python scripts\\gp_ensemble.py --config %s --checkpoints "
      % args.config + " ".join(f"{args.output_prefix}{s}/best_model.pt" for s in args.seeds)
      + " --output outputs/gp_ensemble_all.json")
