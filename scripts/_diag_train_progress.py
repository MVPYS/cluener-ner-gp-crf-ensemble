# -*- coding: utf-8 -*-
"""训练进度速览：python scripts/_diag_train_progress.py <log路径> [--lines N]"""
import os
import re
import sys

path = sys.argv[1]
n = int(sys.argv[sys.argv.index("--lines") + 1]) if "--lines" in sys.argv else 3
if not os.path.exists(path):
    print("日志不存在:", path)
    sys.exit(0)

f1_lines, last_epoch, early = [], None, None
with open(path, "r", encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.rstrip()
        if "F1 (" in line:
            f1_lines.append(re.sub(r"^.*INFO - ", "", line))
        if "Early stopping" in line:
            early = re.sub(r"^.*INFO - ", "", line)
        m = re.search(r"(Epoch \d+:.*?\|.*?\|\s*\d+/\d+.*)$", line)
        if m:
            last_epoch = m.group(1)[:110]
print(f"最近 {n} 条评估:")
for l in f1_lines[-n:]:
    print("  ", l)
if early:
    print("早停:", early)
if last_epoch:
    print("当前进度:", last_epoch)
