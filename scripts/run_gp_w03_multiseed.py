# -*- coding: utf-8 -*-
"""GP full5 w03 多 seed + 集成编排

  A. seeds 43/44/45 训练并逐 seed 正式评估（--evaluate）
  B. 4-seed 集成（k=2 / k=3）
  C. 与 CRF 跨架构集成（k=3）

用法（在 NER-Knowledge-Enhancement 目录下，后台运行）：
    python scripts/run_gp_w03_multiseed.py
"""
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOGS = os.path.join(BASE, "outputs", "logs_retrain")
os.makedirs(LOGS, exist_ok=True)

CFG = os.path.join("config", "config_large_globalpointer_full5_w03.yaml")
PREFIX = os.path.join("outputs", "gp_char", "w03_seed")


def run(cmd, log_name):
    print("[RUN]", " ".join(cmd), "->", log_name, flush=True)
    with open(os.path.join(LOGS, log_name), "a", encoding="utf-8", errors="replace") as log:
        code = subprocess.call(cmd, cwd=BASE, stdout=log, stderr=subprocess.STDOUT)
    print("[EXIT]", code, flush=True)
    return code


def main():
    # A. seeds 43-45（含逐 seed 评估）
    run([PY, "-X", "utf8", "scripts/train_gp_multi_seed.py", "--config", CFG,
         "--seeds", "43", "44", "45", "--epochs", "20", "--evaluate",
         "--output-prefix", PREFIX], "gp_w03_seeds43_45.log")

    ckpts = [os.path.join("outputs/gp_char/seed42_full5_w03/best_model.pt")]
    ckpts += [os.path.join(PREFIX + str(s), "best_model.pt") for s in (43, 44, 45)]
    ckpts = [c for c in ckpts if os.path.exists(os.path.join(BASE, c))]
    print("可用 checkpoint:", len(ckpts), flush=True)
    if len(ckpts) < 2:
        print("W03_MULTISEED_ABORT: checkpoint 不足", flush=True)
        return 1

    # B. 集成 k=2 / k=3
    for k, out in ((2, "gp_w03_ensemble4.json"), (3, "gp_w03_ensemble4_k3.json")):
        run([PY, "-X", "utf8", "scripts/gp_ensemble.py", "--config", CFG,
             "--checkpoints"] + ckpts +
            ["--with-knowledge", "--pred-cache", os.path.join("outputs", "gp_char", "w03_pred_cache.json"),
             "--min-vote", str(k), "--output", os.path.join("outputs", "gp_char", out)],
            "gp_w03_ensemble.log")

    # C. 与 CRF 跨架构集成
    run([PY, "-X", "utf8", "scripts/cross_ensemble.py",
         "--gp-cache", os.path.join("outputs", "gp_char", "w03_pred_cache.json"),
         "--crf-preds", os.path.join("outputs", "crf_char", "crf_char_pred_spans.json"),
         "--min-vote", "3", "--crf-weight", "1",
         "--output", os.path.join("outputs", "gp_char", "gp_w03_crf_ensemble.json")],
        "gp_w03_cross_ensemble.log")

    print("W03_MULTISEED_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
