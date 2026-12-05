# -*- coding: utf-8 -*-
"""从 evaluate_official_ablation.py 移除 gap-decomposition 段

原因：该段用 setdefault 只保留首个预测位置，跨位置计数过计（9 vs 真值 2）。
口径分解统一由 _diag_metric_gap.py 生成 metric_gap_decomposition.json（单一数据源）。
"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "evaluate_official_ablation.py")
t = open(P, encoding="utf-8").read()

marker = "    # ---------- test 口径差异分解（对最佳集成）"
idx = t.find(marker)
assert idx > 0, "未找到分解段起点"

new_tail = '''    json.dump({"rows": rows,
               "note": "口径差异分解（位置/去重）见 outputs/ensemble/metric_gap_decomposition.json，"
                       "由 scripts/_diag_metric_gap.py 生成（本脚本不再计算，避免过计）"},
              open(os.path.join(ROOT, "outputs/ensemble/official_ablation_3level.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved outputs/ensemble/official_ablation_3level.json")


if __name__ == "__main__":
    main()
'''

t = t[:idx] + new_tail
open(P, "w", encoding="utf-8").write(t)
print("patched: 分解段已删除")
