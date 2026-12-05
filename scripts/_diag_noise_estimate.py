# -*- coding: utf-8 -*-
"""从人工审计结果估计标注噪声率与校正后 F1/天花板"""
import csv
import json
import collections
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.path.join(ROOT, "outputs/ensemble/error_audit_100.csv")
PRED = os.path.join(ROOT, "outputs/ensemble/soft_fusion_clean4_base.json")


def main():
    rows = list(csv.DictReader(open(AUDIT, encoding="utf-8-sig")))
    stats = collections.defaultdict(collections.Counter)
    by_type = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        k = r["kind"].strip()
        n = (r["note"] or "").strip().lower()
        stats[k][n] += 1
        by_type[(k, r["type"].strip())][n] += 1

    print("== 审计汇总 ==")
    for k in ("miss", "fp"):
        c = stats[k]
        tot = sum(c.values())
        print(f"  {k}: 总 {tot} | noise={c['noise']} ({c['noise']/tot*100:.0f}%) "
              f"ambiguous={c['ambiguous']} ({c['ambiguous']/tot*100:.0f}%) "
              f"ok={c['ok']} ({c['ok']/tot*100:.0f}%)")

    miss_noise = stats["miss"]["noise"] / max(sum(stats["miss"].values()), 1)
    fp_noise = stats["fp"]["noise"] / max(sum(stats["fp"].values()), 1)

    # 全量桶（来自 nested_error_analysis）
    nea = json.load(open(os.path.join(ROOT, "outputs/ensemble/nested_error_analysis.json"), encoding="utf-8"))
    b = nea["gold_buckets"]
    tp = b["exact"]
    fp_all = sum(nea["fp_buckets"].values())
    fn_all = b["type_swap"] + b["boundary"] + b["missed"]
    print(f"\n== 全量桶 == TP={tp} FP={fp_all} FN={fn_all} (gold={tp+fn_all})")

    def f1(tp_, fp_, fn_):
        p = tp_ / max(tp_ + fp_, 1)
        r = tp_ / max(tp_ + fn_, 1)
        return 2 * p * r / max(p + r, 1e-9), p, r

    base = f1(tp, fp_all, fn_all)
    print(f"现口径: F1={base[0]:.4f} P={base[1]:.4f} R={base[2]:.4f}")

    # 校正：gold 误标（miss 中 noise 比例）删除；gold 漏标（fp 中 noise 比例）补入
    removed = fn_all * miss_noise
    added = fp_all * fp_noise
    tp_c = tp + added
    fn_c = (tp + fn_all - removed) - tp_c
    fp_c = fp_all - added
    corr = f1(tp_c, fp_c, fn_c)
    print(f"\n按审计率校正: 删除 gold {removed:.0f} 条 / 补入正确预测 {added:.0f} 条")
    print(f"校正后: F1={corr[0]:.4f} P={corr[1]:.4f} R={corr[2]:.4f}")
    print(f"→ 若审计率代表全量，本系统对\"校正后标注\"的能力约 {corr[0]:.3f}，"
          f"而现口径上限受标注噪声限制。")

    # 仅按 noise 计、ambiguous 视为错误（保守）与把 ambiguous 折半（中性）两种
    for w_amb, tag in ((0.0, "保守(ambiguous 算错)"), (0.5, "中性(ambiguous 折半)")):
        mn = (stats["miss"]["noise"] + w_amb * stats["miss"]["ambiguous"]) / sum(stats["miss"].values())
        fn_ = (stats["fp"]["noise"] + w_amb * stats["fp"]["ambiguous"]) / sum(stats["fp"].values())
        rem, add = fn_all * mn, fp_all * fn_
        t = tp + add
        f_ = (tp + fn_all - rem) - t
        print(f"{tag}: 校正后 F1={f1(t, fp_all - add, f_)[0]:.4f}")

    print("\n== 按类型噪声（noise/该类型审计数）==")
    for (k, t), c in sorted(by_type.items()):
        tot = sum(c.values())
        print(f"  {k:<5} {t:<13} noise={c['noise']}/{tot}")


if __name__ == "__main__":
    main()
