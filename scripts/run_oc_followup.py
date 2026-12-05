# -*- coding: utf-8 -*-
"""OpenConcepts 后续实验编排
  B. 对照：关闭 OC（HowNet+Gazetteer+GeoNames 生效）seed42 —— 隔离 OC 净贡献
  C. GP+OC seeds 43-45 + 逐 seed 评估
  D. OC 4-seed 集成（--with-knowledge）并与干净集成 0.8157 对比

用法（在 NER-Knowledge-Enhancement 目录下，后台运行）：
    python scripts/run_oc_followup.py
"""
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
LOGS = os.path.join(BASE, "outputs", "logs_retrain")
os.makedirs(LOGS, exist_ok=True)

CFG_OFF = os.path.join("config", "config_large_globalpointer_openconcepts_off.yaml")
CFG_OC = os.path.join("config", "config_large_globalpointer_openconcepts.yaml")


def run(cmd, log_name):
    print("[RUN]", " ".join(cmd), "->", log_name, flush=True)
    with open(os.path.join(LOGS, log_name), "a", encoding="utf-8", errors="replace") as log:
        code = subprocess.call(cmd, cwd=BASE, stdout=log, stderr=subprocess.STDOUT)
    print("[EXIT]", code, flush=True)
    return code


def main():
    # B. OC 关闭对照
    if not os.path.exists(os.path.join(BASE, "outputs/gp_char/seed42_nooc/best_model.pt")):
        run([PY, "-X", "utf8", "scripts/train_globalpointer.py", "--config", CFG_OFF,
             "--seed", "42"], "gp_nooc_seed42.log")
    run([PY, "-X", "utf8", "scripts/evaluate_globalpointer.py", "--config", CFG_OFF,
         "--checkpoint", os.path.join("outputs/gp_char/seed42_nooc/best_model.pt"),
         "--output", os.path.join("outputs/gp_char/gp_nooc_seed42_result.json")],
        "gp_nooc_seed42_eval.log")

    # C. GP+OC seeds 43-45
    run([PY, "-X", "utf8", "scripts/train_gp_multi_seed.py", "--config", CFG_OC,
         "--seeds", "43", "44", "45", "--epochs", "20",
         "--output-prefix", os.path.join("outputs", "gp_char", "oc_seed")],
        "gp_oc_seeds43_45.log")
    for s in (43, 44, 45):
        ck = os.path.join("outputs", "gp_char", f"oc_seed{s}", "best_model.pt")
        if os.path.exists(os.path.join(BASE, ck)):
            run([PY, "-X", "utf8", "scripts/evaluate_globalpointer.py", "--config", CFG_OC,
                 "--checkpoint", ck,
                 "--output", os.path.join("outputs", "gp_char", f"oc_seed{s}_result.json")],
                f"gp_oc_seed{s}_eval.log")

    # D. OC 4 seed 集成
    ckpts = [os.path.join("outputs/gp_char/seed42_oc/best_model.pt")] + \
            [os.path.join("outputs/gp_char", f"oc_seed{s}", "best_model.pt") for s in (43, 44, 45)]
    ckpts = [c for c in ckpts if os.path.exists(os.path.join(BASE, c))]
    if len(ckpts) >= 2:
        run([PY, "-X", "utf8", "scripts/gp_ensemble.py", "--config", CFG_OC,
             "--checkpoints"] + ckpts +
            ["--with-knowledge",
             "--pred-cache", os.path.join("outputs", "gp_char", "oc_pred_cache.json"),
             "--min-vote", "2",
             "--output", os.path.join("outputs", "gp_char", "gp_oc_ensemble4.json")],
            "gp_oc_ensemble.log")
    print("OC_FOLLOWUP_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
