# -*- coding: utf-8 -*-
"""① 汇总结果表 CSV；② 最优池在 address/position 的错误分类（CPU）

产物：
  outputs/ensemble/final_results_table.csv
  outputs/ensemble/error_taxonomy_best.json
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]

# 来源：各自 JSON 产物（dev 口径）
ROWS = [
    ("CRF clean (fp16)", "crf_char/crf_fp16_three_check.json"),
    ("CRF clean (fp32)", "crf_char/crf_fp32_three.json"),
    ("GP clean s42（分数压平）", "ensemble/official_ablation_3level.json#GP 干净 s42（分数压平）"),
    ("GP w03 s42", "ensemble/official_ablation_3level.json#GP w03 s42（分数压平）"),
    ("GP recipe s42", "ensemble/official_ablation_3level.json#GP recipe s42（分数压平）"),
    ("MacBERT clean", "ensemble/single_macbert.json"),
    ("MacBERT recipe", "ensemble/single_macbert_recipe.json"),
    ("ELECTRA clean", "ensemble/single_electra.json"),
    ("ELECTRA recipe", "ensemble/single_electra_recipe.json"),
    ("hard vote clean4 k=2（分数压平）", "ensemble/official_ablation_3level.json#集成 clean4 k=2（票数压平）"),
    ("hard vote clean4+CRF k=2.75", "ensemble/official_ablation_3level.json#集成 clean4+CRF k=2.75（票数压平）"),
]


def main():
    out_rows = []
    abl_path = os.path.join(ROOT, "outputs/ensemble/official_ablation_3level.json")
    abl = json.load(open(abl_path, encoding="utf-8")) if os.path.exists(abl_path) else {"rows": []}
    abl_map = {r["name"]: r for r in abl.get("rows", [])}

    for name, src in ROWS:
        if "#" in src:
            key = src.split("#", 1)[1]
            r = abl_map.get(key)
            if not r:
                print("skip (缺消融行):", name)
                continue
            out_rows.append({"system": name, "micro": r["micro"], "macro": r["macro"], "string_macro": r["test"]})
        else:
            p = os.path.join(ROOT, "outputs", src)
            if not os.path.exists(p):
                print("skip (缺文件):", name)
                continue
            d = json.load(open(p, encoding="utf-8"))
            if "dev_micro" in d:
                out_rows.append({"system": name, "micro": d["dev_micro"],
                                 "macro": d["dev_macro"], "string_macro": d["dev_string_macro"]})
            elif "dev_strict_micro" in d:
                out_rows.append({"system": name, "micro": d["dev_strict_micro"],
                                 "macro": d["official_macro"], "string_macro": d["official_test_macro"]})
            else:
                s = d["strict"]
                out_rows.append({"system": name, "micro": round(s["f1"], 4),
                                 "macro": None, "string_macro": None})

    # OOF 口径的两项（论文主用）
    for name, f in (("hard vote clean4+CRF（OOF）", "ensemble/oof_base4_dump.json"),
                    ("hard vote clean4+MacBERT-recipe+ELECTRA+CRF（OOF，最优）",
                     "ensemble/oof_m6_macrecipe_elc.json")):
        p = os.path.join(ROOT, "outputs", f)
        d = json.load(open(p, encoding="utf-8"))
        out_rows.append({"system": name, "micro": d["oof_micro"], "macro": d["oof_macro"],
                         "string_macro": d["oof_string_macro"]})

    dst = os.path.join(ROOT, "outputs/ensemble/final_results_table.csv")
    with open(dst, "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=["system", "micro", "macro", "string_macro"])
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    print("结果表 ->", dst)
    for r in out_rows:
        print(f"  {r['system']:<46} {r['micro']} {r['macro']} {r['string_macro']}")

    # ---- 错误分类：最优池 address / position
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    best = [[(int(a), int(b), c) for a, b, c in s]
            for s in json.load(open(os.path.join(ROOT, "outputs/ensemble/oof_m6_macrecipe_elc.json"),
                                    encoding="utf-8"))["oof_preds"]]
    tax = {}
    for t in ("address", "position"):
        stats = {"fn_total": 0, "fn_boundary": 0, "fn_type_confusion": 0, "fn_missing": 0,
                 "fp_total": 0, "fp_boundary": 0, "fp_type_confusion": 0, "fp_spurious": 0}
        for i, g in enumerate(gold):
            g_t = {e for e in g if e[2] == t}
            p_t = {e for e in best[i] if e[2] == t}
            for e in g_t - p_t:
                stats["fn_total"] += 1
                overlaps = [q for q in p_t if not (q[1] < e[0] or q[0] > e[1])]
                if overlaps:
                    stats["fn_boundary"] += 1
                else:
                    same_span_other = [q for q in best[i] if q[0] == e[0] and q[1] == e[1]]
                    if same_span_other:
                        stats["fn_type_confusion"] += 1
                    else:
                        stats["fn_missing"] += 1
            for e in p_t - g_t:
                stats["fp_total"] += 1
                overlaps = [q for q in g_t if not (q[1] < e[0] or q[0] > e[1])]
                if overlaps:
                    stats["fp_boundary"] += 1
                else:
                    same_span_other = [q for q in g if q[0] == e[0] and q[1] == e[1]]
                    if same_span_other:
                        stats["fp_type_confusion"] += 1
                    else:
                        stats["fp_spurious"] += 1
        tax[t] = stats

    dst2 = os.path.join(ROOT, "outputs/ensemble/error_taxonomy_best.json")
    json.dump(tax, open(dst2, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n错误分类（最优池）:")
    for t, s in tax.items():
        print(f"  {t}: FN {s['fn_total']} = 边界 {s['fn_boundary']} + 类型混 {s['fn_type_confusion']} + 漏检 {s['fn_missing']}")
        print(f"  {' ' * len(t)}  FP {s['fp_total']} = 边界 {s['fp_boundary']} + 类型混 {s['fp_type_confusion']} + 虚报 {s['fp_spurious']}")
    print("taxonomy ->", dst2)


if __name__ == "__main__":
    main()
