# -*- coding: utf-8 -*-
"""更正 29.9 中"软融合与硬投票打平"的结论（gold 口径 bug 导致高估 0.16）"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OLD = '''1. **软融合与硬投票打平**（0.8212 vs 0.8210，差 +0.0002，CI 几乎重合）——修复"硬投票丢高召回互补性"的机制缺陷后，收益在噪声内；'''
NEW = '''1. ~~**软融合与硬投票打平**（0.8212 vs 0.8210）~~ **【已更正，见 29.16】**：软融合的评估 gold 误用候选表
   gold 标记（3060 条）而非完整 dev gold（3072 条），F1 被高估约 0.16；用完整 gold 重算后
   软融合为 0.8191~0.8197，**低于硬投票 0.8218**，"打平"结论撤回；'''

for rel in ["交接文档.md", os.path.join("outputs", "gp_char", "说明.md")]:
    p = os.path.join(BASE, rel)
    t = open(p, encoding="utf-8").read()
    if OLD in t:
        open(p, "w", encoding="utf-8").write(t.replace(OLD, NEW, 1))
        print(rel, "已更正")
    else:
        print(rel, "未找到目标句（跳过）")
