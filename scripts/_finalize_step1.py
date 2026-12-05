# -*- coding: utf-8 -*-
"""第 1 步收尾：
1) 评估 final_model.pt（官方取法）与 best_model.pt（我们的取法），三口径
2) 关闭 save_final 开关（改回 false，保留字段）
3) 全局核查没有任何配置仍为 true
"""
import json
import os
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
CFG = os.path.join(ROOT, "config/config_large_clean_crf_fp32_final4.yaml")
OUT_DIR = os.path.join(ROOT, "outputs/crf_char/seed42_fp32_final4")


def eval_ckpt(ckpt_path, out_json):
    cmd = [PY, "-X", "utf8", "scripts/evaluate_crf_three_metrics.py",
           "--config", "config/config_large_clean_crf_fp32_final4.yaml",
           "--checkpoint", os.path.join("outputs/crf_char/seed42_fp32_final4", ckpt_path),
           "--output", out_json]
    subprocess.call(cmd, cwd=ROOT)
    p = os.path.join(ROOT, out_json)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def main():
    results = {}
    for name, fname, out in (("final(epoch4)", "final_model.pt", "outputs/crf_char/mirror_final_three.json"),
                             ("best(dev选优)", "best_model.pt", "outputs/crf_char/mirror_best_three.json")):
        p = os.path.join(OUT_DIR, fname)
        if not os.path.exists(p):
            print(f"[skip] {name} 不存在: {p}")
            continue
        print(f"\n=== 评估 {name} ===", flush=True)
        r = eval_ckpt(fname, out)
        if r:
            results[name] = r

    print("\n===== 第 1 步汇总 =====")
    for k, v in results.items():
        print(f"{k:<14} strict={v['dev_strict_micro']:.4f}  macro={v['official_macro']:.4f}  "
              f"test={v['official_test_macro']:.4f}  (P={v['dev_p']:.4f} R={v['dev_r']:.4f})")

    # ---- 关闭 save_final
    t = open(CFG, encoding="utf-8").read()
    if "save_final: true" in t:
        t = t.replace("save_final: true                 # 第 1 步：取最终 checkpoint（非 best）",
                      "save_final: false                # 默认关闭：仅在需要最终 checkpoint 的实验里临时打开")
        open(CFG, "w", encoding="utf-8").write(t)
        print("\nsave_final 已关闭:", "save_final: false" in open(CFG, encoding="utf-8").read())
    else:
        print("\nsave_final 已是关闭状态")

    # ---- 全局核查
    hits = []
    for fn in os.listdir(os.path.join(ROOT, "config")):
        if not fn.endswith(".yaml"):
            continue
        fp = os.path.join(ROOT, "config", fn)
        txt = open(fp, encoding="utf-8", errors="replace").read()
        if "save_final: true" in txt:
            hits.append(fn)
    print("仍为 true 的配置:", hits if hits else "无")
    json.dump(results, open(os.path.join(ROOT, "outputs/crf_char/mirror_step1_summary.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
