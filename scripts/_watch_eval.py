# -*- coding: utf-8 -*-
"""等待训练日志出现新评估（事件驱动，减少空转）

用法: python scripts/_watch_eval.py --log <path> --max-wait 1500 --min-evals 1
行为: 每 20s 轮询，若评估行数比开始时增加，立即打印新增行并退出；超时则打印当前状态退出。
"""
import argparse
import os
import re
import time


def count_evals(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            data = f.read()
    except FileNotFoundError:
        return 0, []
    lines = [l for l in re.split(r"[\r\n]+", data) if "评估 F1" in l]
    return len(lines), lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--max-wait", type=int, default=1500)
    ap.add_argument("--poll", type=int, default=20)
    args = ap.parse_args()

    path = args.log
    if not os.path.isabs(path):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), path)

    start_n, _ = count_evals(path)
    t0 = time.time()
    while time.time() - t0 < args.max_wait:
        n, lines = count_evals(path)
        if n > start_n:
            print(f"[新评估 +{n - start_n}]")
            for l in lines[start_n:]:
                print("  " + l.split("INFO - ")[-1].strip())
            return
        time.sleep(args.poll)

    n, lines = count_evals(path)
    print(f"[超时 {args.max_wait}s] 评估数={n}（起始 {start_n}）")
    for l in lines[-2:]:
        print("  " + l.split("INFO - ")[-1].strip())


if __name__ == "__main__":
    main()
