# -*- coding: utf-8 -*-
"""导出全部 8 个 GP 模型的 dev 候选分数（软融合用）"""
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOG = os.path.join(BASE, "outputs", "logs_retrain", "score_dump_gp.log")

JOBS = [
    # (名称, config, checkpoint, with_knowledge)
    ("gp_clean_seed42", "config/config_large_globalpointer.yaml", "outputs/gp_char/seed42/best_model.pt", False),
    ("gp_clean_seed43", "config/config_large_globalpointer.yaml", "outputs/gp_char/seed43/best_model.pt", False),
    ("gp_clean_seed44", "config/config_large_globalpointer.yaml", "outputs/gp_char/seed44/best_model.pt", False),
    ("gp_clean_seed45", "config/config_large_globalpointer.yaml", "outputs/gp_char/seed45/best_model.pt", False),
    ("gp_w03_seed42", "config/config_large_globalpointer_full5_w03.yaml", "outputs/gp_char/seed42_full5_w03/best_model.pt", True),
    ("gp_w03_seed43", "config/config_large_globalpointer_full5_w03.yaml", "outputs/gp_char/w03_seed43/best_model.pt", True),
    ("gp_w03_seed44", "config/config_large_globalpointer_full5_w03.yaml", "outputs/gp_char/w03_seed44/best_model.pt", True),
    ("gp_w03_seed45", "config/config_large_globalpointer_full5_w03.yaml", "outputs/gp_char/w03_seed45/best_model.pt", True),
]


def main():
    with open(LOG, "a", encoding="utf-8", errors="replace") as log:
        for name, cfg, ckpt, with_k in JOBS:
            out = f"outputs/gp_char/scores_{name}.json"
            if os.path.exists(os.path.join(BASE, out)):
                print(f"[skip] {name}", flush=True)
                continue
            cmd = [PY, "-X", "utf8", "scripts/score_dump_gp.py", "--config", cfg,
                   "--checkpoint", ckpt, "--output", out, "--topk", "5"]
            if with_k:
                cmd.append("--with-knowledge")
            print("[dump]", name, flush=True)
            log.write("\n===== " + name + " =====\n")
            log.flush()
            code = subprocess.call(cmd, cwd=BASE, stdout=log, stderr=subprocess.STDOUT)
            print(f"[exit] {name} -> {code}", flush=True)
    print("SCORE_DUMP_GP_DONE", flush=True)


if __name__ == "__main__":
    main()
