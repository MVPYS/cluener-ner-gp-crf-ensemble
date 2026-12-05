# -*- coding: utf-8 -*-
"""修正 29.14 的两处表述（a/b）并补 fp16 结论；随后导出 final4 两 checkpoint 的预测 span"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

S1 = '''`save_final: true`（结束保存 `final_model.pt`），保留 BIO 21 + Viterbi + 末层特征（即只改"精度/选模"两项）。'''
S1new = '''`save_final: true`（结束保存 `final_model.pt`），保留 BIO 21 + Viterbi + 末层特征。
相对**原基线**共改了三项（fp32、20→4 epochs、best→final）；相对**第 0 步 fp32 对照**改了两项（轮数 + 选模）——
因此不能把差异单独归因于"精度/选模"两项。'''

S2 = '''1. **选模效应**在 macro/test 上约 +0.36~0.37，比 strict（+0.15）更明显——官方"取最终 checkpoint"确实吃亏，
   这是"选模差异"的首次量化；
2. 4-epoch final（0.8036）与本项目 20-epoch best（0.8026）在 strict 上仅差 0.10（噪声内），
   说明**训练轮数不是主要变量**；'''
S2new = '''1. **选模效应**在 macro/test 上约 +0.36~0.37、strict +0.15；方向与"取最终 checkpoint 吃亏"一致，
   但该差值在 **dev 上测得**（best 按 dev F1 挑选），含"dev 选模偏置"，属**上界估计**，换到 test 会缩水；
2. **轮数与选模效应无法跨运行分离**：final4 相对原基线同时改了三项（fp32 / 20→4 epochs / best→final），
   所有跨运行差异（≤0.25 strict）均在单 seed 噪声内；用本次实测的选模效应反推，
   4ep-best≈0.8051 反而略高于 20ep-best 0.8026；'''

S3 = '''**开关状态**：`save_final` 已改回 `false`，全局核查无任何配置仍为 true；'''
S3new = '''**补充（fp16 对照，见 29.13）**：strict 持平（0.8026 vs 0.8026），macro/test 各 +0.44
（0.7972→0.8016 / 0.8000→0.8044），单次运行噪声内。

**开关状态**：`save_final` 已改回 `false`，全局核查无任何配置仍为 true；'''

for rel in ["交接文档.md", os.path.join("outputs", "gp_char", "说明.md")]:
    p = os.path.join(BASE, rel)
    t = open(p, encoding="utf-8").read()
    report = []
    for old, new, tag in ((S1, S1new, "a"), (S2, S2new, "b"), (S3, S3new, "fp16")):
        if old in t:
            t = t.replace(old, new, 1)
            report.append(f"{tag}:ok")
        else:
            report.append(f"{tag}:MISSING")
    open(p, "w", encoding="utf-8").write(t)
    print(rel, report)
