# -*- coding: utf-8 -*-
"""OpenConcepts 消融汇总：GP / CRF 各配置 + 集成对比"""
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FILES = [
    ("GP clean (seed42)", "outputs/gp_char/seed42/result.json"),
    ("GP how-net only (seed42)", "outputs/gp_char/gp_knowledge_seed42_result.json"),
    ("GP OC-off control (seed42)", "outputs/gp_char/gp_nooc_seed42_result.json"),
    ("GP + OC (seed42)", "outputs/gp_char/gp_oc_seed42_result.json"),
    ("GP clean ensemble k2", "outputs/gp_char/gp_char_ensemble4.json"),
    ("GP + OC ensemble", "outputs/gp_char/gp_oc_ensemble4.json"),
    ("CRF clean", "outputs/crf_char/crf_char_result.json"),
    ("CRF how-net only (v4)", "outputs/crf_char/crf_knowledge_v4_result.json"),
    ("CRF + OC (v4)", "outputs/crf_char/crf_oc_v4_result.json"),
]


def load(rel):
    p = os.path.join(BASE, rel)
    if not os.path.exists(p):
        return None
    try:
        d = json.load(open(p, encoding="utf-8"))
        return d
    except Exception:
        return None


def main():
    rows = []
    for name, rel in FILES:
        d = load(rel)
        if d is None:
            rows.append((name, None, None))
            continue
        s = d["strict"]
        macro = sum(v["f1"] for v in d["per_type"].values()) / len(d["per_type"])
        rows.append((name, s, macro))
    print("%-30s %8s %8s %8s %8s" % ("配置", "P", "R", "F1", "宏平均"))
    for name, s, macro in rows:
        if s is None:
            print("%-30s %8s %8s %8s %8s" % (name, "-", "-", "未生成", "-"))
        else:
            print("%-30s %8.4f %8.4f %8.4f %8.4f" % (name, s["precision"], s["recall"], s["f1"], macro))

    # 逐类型对比（存在的组合）
    trio = [("GP clean", "outputs/gp_char/seed42/result.json"),
            ("GP+OC", "outputs/gp_char/gp_oc_se42_result.json")]
    gp = [("clean", "outputs/gp_char/seed42/result.json"),
          ("hownet", "outputs/gp_char/gp_knowledge_seed42_result.json"),
          ("nooc", "outputs/gp_char/gp_nooc_seed42_result.json"),
          ("oc", "outputs/gp_char/gp_oc_seed42_result.json")]
    ds = [(n, load(r)) for n, r in gp]
    if all(d is not None for _, d in ds):
        print("\nGP 逐类型 F1: clean / hownet-only / OC-off / OC")
        for t in ds[0][1]["per_type"]:
            vals = [d["per_type"][t]["f1"] for _, d in ds]
            print("  %-13s %.4f / %.4f / %.4f / %.4f" % (t, *vals))


if __name__ == "__main__":
    main()
