# -*- coding: utf-8 -*-
"""Phase 3：
  A. CRF + 知识 v4 训练与评估（补齐 2×2 消融矩阵）
  B. GP + 知识 seeds 43-45 训练与逐 seed 评估
  C. 4 个知识 GP 模型（42-45）投票集成（--with-knowledge）
  D. 知识 GP 集成 × CRF 跨架构集成（对照干净的 0.8210）

用法（在 NER-Knowledge-Enhancement 目录下，后台运行）：
    python scripts/run_phase3.py
"""
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOGS = os.path.join(BASE, "outputs", "logs_retrain")
os.makedirs(LOGS, exist_ok=True)

CFG_GP_KNOW = os.path.join("config", "config_large_globalpointer_knowledge.yaml")
CFG_CRF_KNOW = os.path.join("config", "config_large_knowledge_crf_v4.yaml")


def run(cmd, log_name, quiet=False):
    print("[RUN]", " ".join(cmd), "->", log_name, flush=True)
    with open(os.path.join(LOGS, log_name), "a", encoding="utf-8", errors="replace") as log:
        code = subprocess.call(cmd, cwd=BASE, stdout=(subprocess.DEVNULL if quiet else log),
                               stderr=(subprocess.DEVNULL if quiet else subprocess.STDOUT))
    print("[EXIT]", code, flush=True)
    return code


def main():
    # ---------- A. CRF + 知识 v4 ----------
    if not os.path.exists(os.path.join(BASE, "outputs/crf_char/seed42_knowledge_v4/best_model.pt")):
        run([PY, "-X", "utf8", "scripts/train.py", "--config", CFG_CRF_KNOW,
             "--no-weak-oversample", "--seed", "42"], "crf_knowledge_v4.log")
    run([PY, "-X", "utf8", "scripts/evaluate.py", "--config", CFG_CRF_KNOW,
         "--checkpoint", os.path.join("outputs/crf_char/seed42_knowledge_v4/best_model.pt"),
         "--output", os.path.join("outputs/crf_char/crf_knowledge_v4_result.json")],
        "crf_knowledge_v4_eval.log")

    # ---------- B. GP + 知识 seeds 43-45 ----------
    run([PY, "-X", "utf8", "scripts/train_gp_multi_seed.py",
         "--config", CFG_GP_KNOW, "--seeds", "43", "44", "45", "--epochs", "20",
         "--output-prefix", os.path.join("outputs", "gp_char", "know_seed")],
        "gp_knowledge_seeds43_45.log")
    for s in (43, 44, 45):
        ck = os.path.join("outputs", "gp_char", f"know_seed{s}", "best_model.pt")
        if os.path.exists(os.path.join(BASE, ck)):
            run([PY, "-X", "utf8", "scripts/evaluate_globalpointer.py", "--config", CFG_GP_KNOW,
                 "--checkpoint", ck,
                 "--output", os.path.join("outputs", "gp_char", f"know_seed{s}_result.json")],
                f"gp_knowledge_seed{s}_eval.log")

    # ---------- C. 知识 GP 集成 ----------
    ckpts = []
    for p in [os.path.join("outputs/gp_char/seed42_knowledge/best_model.pt")] + \
             [os.path.join("outputs/gp_char", f"know_seed{s}", "best_model.pt") for s in (43, 44, 45)]:
        if os.path.exists(os.path.join(BASE, p)):
            ckpts.append(p)
    if len(ckpts) >= 2:
        run([PY, "-X", "utf8", "scripts/gp_ensemble.py", "--config", CFG_GP_KNOW,
             "--checkpoints"] + ckpts +
            ["--with-knowledge",
             "--pred-cache", os.path.join("outputs", "gp_char", "know_pred_cache.json"),
             "--output", os.path.join("outputs", "gp_char", "gp_knowledge_ensemble4.json")],
            "gp_knowledge_ensemble.log")

        # ---------- D. 知识 GP 集成 × CRF 跨架构集成 ----------
        run([PY, "-X", "utf8", "scripts/cross_ensemble.py",
             "--gp-cache", os.path.join("outputs", "gp_char", "know_pred_cache.json"),
             "--crf-preds", os.path.join("outputs", "crf_char", "crf_char_pred_spans.json"),
             "--min-vote", "3", "--crf-weight", "1",
             "--output", os.path.join("outputs", "gp_char", "gp_knowledge_crf_ensemble.json")],
            "gp_knowledge_cross_ensemble.log")
    print("PHASE3_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
