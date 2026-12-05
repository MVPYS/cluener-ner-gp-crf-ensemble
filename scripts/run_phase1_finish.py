# -*- coding: utf-8 -*-
"""Phase 1 收尾：评估 4 个干净 GP seed -> 4 seed 集成 -> 重新封装 artifact

用法（在 NER-Knowledge-Enhancement 目录下）：
    python scripts/run_phase1_finish.py
"""
import json
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOGS = os.path.join(BASE, "outputs", "logs_retrain")
os.makedirs(LOGS, exist_ok=True)

SEEDS = [42, 43, 44, 45]
CONFIG_GP = os.path.join("config", "config_large_globalpointer.yaml")


def run(cmd, log_name):
    log_path = os.path.join(LOGS, log_name)
    print("[RUN]", " ".join(cmd), "->", log_name, flush=True)
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        code = subprocess.call(cmd, cwd=BASE, stdout=log, stderr=subprocess.STDOUT)
    print("[EXIT]", code, flush=True)
    return code


def main():
    ckpts = []
    for s in SEEDS:
        ck = os.path.join(BASE, "outputs", "gp_char", f"seed{s}", "best_model.pt")
        if not os.path.exists(ck):
            print("缺失 checkpoint，跳过 seed", s, flush=True)
            continue
        ckpts.append(ck)
        rel_ck = os.path.relpath(ck, BASE)
        run([PY, "-X", "utf8", "scripts/evaluate_globalpointer.py",
             "--config", CONFIG_GP, "--checkpoint", rel_ck, "--no-knowledge",
             "--output", os.path.join("outputs", "gp_char", f"seed{s}", "result.json")],
            f"phase1_eval_seed{s}.log")

    if len(ckpts) < 2:
        print("有效 checkpoint 不足 2 个，跳过集成/封装", flush=True)
        return 1

    rel_ckpts = [os.path.relpath(c, BASE) for c in ckpts]
    run([PY, "-X", "utf8", "scripts/gp_ensemble.py", "--config", CONFIG_GP,
         "--checkpoints"] + rel_ckpts +
        ["--pred-cache", os.path.join("outputs", "gp_char", "gp_char_pred_cache.json"),
         "--output", os.path.join("outputs", "gp_char", "gp_char_ensemble4.json")],
        "phase1_ensemble.log")

    run([PY, "-X", "utf8", "scripts/package_gp_ensemble.py", "--config", CONFIG_GP,
         "--checkpoints"] + rel_ckpts +
        ["--output", os.path.join("outputs", "gp_char", "gp_ensemble_model_char.pt"),
         "--thresholds", json.dumps({"default": 3})],
        "phase1_package.log")
    print("Phase 1 收尾完成", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
