# -*- coding: utf-8 -*-
"""OpenConcepts 训练编排：GP+OC seed42 → CRF+OC v4

用法（在 NER-Knowledge-Enhancement 目录下，后台运行）：
    python scripts/run_oc_phase.py
"""
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOGS = os.path.join(BASE, "outputs", "logs_retrain")
os.makedirs(LOGS, exist_ok=True)

CFG_GP_OC = os.path.join("config", "config_large_globalpointer_openconcepts.yaml")
CFG_CRF_OC = os.path.join("config", "config_large_knowledge_crf_openconcepts.yaml")


def run(cmd, log_name):
    print("[RUN]", " ".join(cmd), "->", log_name, flush=True)
    with open(os.path.join(LOGS, log_name), "a", encoding="utf-8", errors="replace") as log:
        code = subprocess.call(cmd, cwd=BASE, stdout=log, stderr=subprocess.STDOUT)
    print("[EXIT]", code, flush=True)
    return code


def main():
    # A. GP + OpenConcepts（seed 42）
    if not os.path.exists(os.path.join(BASE, "outputs/gp_char/seed42_oc/best_model.pt")):
        run([PY, "-X", "utf8", "scripts/train_globalpointer.py", "--config", CFG_GP_OC,
             "--seed", "42"], "gp_oc_seed42.log")
    run([PY, "-X", "utf8", "scripts/evaluate_globalpointer.py", "--config", CFG_GP_OC,
         "--checkpoint", os.path.join("outputs/gp_char/seed42_oc/best_model.pt"),
         "--output", os.path.join("outputs/gp_char/gp_oc_seed42_result.json")],
        "gp_oc_seed42_eval.log")

    # B. CRF + OpenConcepts（v4 输入层注入）
    if not os.path.exists(os.path.join(BASE, "outputs/crf_char/seed42_oc_v4/best_model.pt")):
        run([PY, "-X", "utf8", "scripts/train.py", "--config", CFG_CRF_OC,
             "--no-weak-oversample", "--seed", "42"], "crf_oc_v4.log")
    run([PY, "-X", "utf8", "scripts/evaluate.py", "--config", CFG_CRF_OC,
         "--checkpoint", os.path.join("outputs/crf_char/seed42_oc_v4/best_model.pt"),
         "--output", os.path.join("outputs/crf_char/crf_oc_v4_result.json")],
        "crf_oc_v4_eval.log")
    print("OC_PHASE_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
