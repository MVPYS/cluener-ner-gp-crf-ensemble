# -*- coding: utf-8 -*-
"""seeds 46/47 完成后的一键评测：
1) 为 seed46/47 生成 span 缓存
2) 合并 clean6 = clean4 + seed46 + seed47
3) 评测若干池（全部 OOF 选 k + CRF w=1）
4) 输出汇总 JSON
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
CLEAN_CFG = "config/config_large_globalpointer.yaml"
MAC_RECIPE = ("config/config_large_globalpointer_macbert_recipe.yaml",
              "outputs/gp_char/macbert_recipe/best_model.pt")
ELC_CLEAN = ("config/config_large_globalpointer_electra_w03.yaml",
             "outputs/gp_char/electra_w03/best_model.pt")


def run(cmd):
    print(">>", " ".join(cmd[1:3]), flush=True)
    subprocess.call(cmd, cwd=ROOT)


def build_cache(cfg, ckpt, out):
    run([PY, "-X", "utf8", "scripts/gp_ensemble.py", "--config", cfg, "--checkpoints", ckpt,
         "--min-vote", "1", "--pred-cache", out, "--output", out.replace("_pred_cache", "_single")])


def main():
    c46 = "outputs/gp_char/seed46_pred_cache.json"
    c47 = "outputs/gp_char/seed47_pred_cache.json"
    for seed, out in (("46", c46), ("47", c47)):
        if not os.path.exists(os.path.join(ROOT, out)):
            build_cache(CLEAN_CFG, f"outputs/gp_char/clean_seed{seed}/best_model.pt", out)

    # clean6 = clean4 + 46 + 47
    run([PY, "-X", "utf8", "scripts/merge_pred_caches.py",
         "--caches", "outputs/gp_char/gp_char_pred_cache.json", c46, c47,
         "--output", "outputs/gp_char/clean6_pred_cache.json"])

    pools = {
        "clean6+CRF": ["outputs/gp_char/clean6_pred_cache.json"],
        "clean6+macbert_recipe+CRF": ["outputs/gp_char/clean6_pred_cache.json",
                                      "outputs/gp_char/macbert_recipe_pred_cache.json"],
        "clean6+macbert_recipe+electra+CRF": ["outputs/gp_char/clean6_pred_cache.json",
                                              "outputs/gp_char/macbert_recipe_pred_cache.json",
                                              "outputs/gp_char/electra_pred_cache.json"],
    }
    summary = {}
    for name, caches in pools.items():
        out = f"outputs/ensemble/oof_{name.replace('+', '_')}.json"
        args = [PY, "-X", "utf8", "scripts/oof_vote_k.py"]
        if len(caches) == 1:
            args += ["--gp-cache", caches[0]]
        else:
            merged = f"outputs/gp_char/_tmp_{name.replace('+', '_')}.json"
            run([PY, "-X", "utf8", "scripts/merge_pred_caches.py", "--caches", *caches,
                 "--output", merged])
            args += ["--gp-cache", merged]
        args += ["--crf-spans", "outputs/crf_char/crf_char_pred_spans.json",
                 "--crf-w", "1", "--output", out]
        run(args)
        if os.path.exists(os.path.join(ROOT, out)):
            d = json.load(open(os.path.join(ROOT, out), encoding="utf-8"))
            summary[name] = {k: d[k] for k in ("oof_micro", "oof_macro", "oof_string_macro")}

    print("\n===== 6-seed 汇总 =====")
    for k, v in summary.items():
        print(f"{k:<40} micro={v['oof_micro']:.4f} macro={v['oof_macro']:.4f} s-macro={v['oof_string_macro']:.4f}")
    json.dump(summary, open(os.path.join(ROOT, "outputs/ensemble/clean6_summary.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
