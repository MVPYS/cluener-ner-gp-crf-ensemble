# -*- coding: utf-8 -*-
"""Phase 2：知识增强实验（HowNet + Gazetteer + GeoNames 三通道；词向量文件缺失）

  A. GP + 知识 seed42 训练与评估（config_large_globalpointer_knowledge.yaml）
  B. CRF + 知识 v4 训练与评估（config_large_knowledge_crf_v4.yaml）

用法（在 NER-Knowledge-Enhancement 目录下）：
    python scripts/run_phase2.py
"""
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOGS = os.path.join(BASE, "outputs", "logs_retrain")
os.makedirs(LOGS, exist_ok=True)


def run(cmd, log_name):
    with open(os.path.join(LOGS, log_name), "a", encoding="utf-8", errors="replace") as log:
        print("[RUN]", " ".join(cmd), "->", log_name, flush=True)
        code = subprocess.call(cmd, cwd=BASE, stdout=log, stderr=subprocess.STDOUT)
    print("[EXIT]", code, flush=True)
    return code


def main():
    # A. GP + 知识
    run([PY, "-X", "utf8", "scripts/train_globalpointer.py",
         "--config", os.path.join("config", "config_large_globalpointer_knowledge.yaml"),
         "--seed", "42"], "gp_knowledge_seed42.log")
    if os.path.exists(os.path.join(BASE, "outputs/gp_char/seed42_knowledge/best_model.pt")):
        run([PY, "-X", "utf8", "scripts/evaluate_globalpointer.py",
             "--config", os.path.join("config", "config_large_globalpointer_knowledge.yaml"),
             "--checkpoint", os.path.join("outputs/gp_char/seed42_knowledge/best_model.pt"),
             "--output", os.path.join("outputs/gp_char/gp_knowledge_seed42_result.json")],
            "gp_knowledge_seed42_eval.log")

    # B. CRF + 知识 v4
    run([PY, "-X", "utf8", "scripts/train.py",
         "--config", os.path.join("config", "config_large_knowledge_crf_v4.yaml"),
         "--no-weak-oversample", "--seed", "42"], "crf_knowledge_v4.log")
    if os.path.exists(os.path.join(BASE, "outputs/crf_char/seed42_knowledge_v4/best_model.pt")):
        run([PY, "-X", "utf8", "scripts/evaluate.py",
             "--config", os.path.join("config", "config_large_knowledge_crf_v4.yaml"),
             "--checkpoint", os.path.join("outputs/crf_char/seed42_knowledge_v4/best_model.pt"),
             "--output", os.path.join("outputs/crf_char/crf_knowledge_v4_result.json")],
            "crf_knowledge_v4_eval.log")
    print("PHASE2_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
