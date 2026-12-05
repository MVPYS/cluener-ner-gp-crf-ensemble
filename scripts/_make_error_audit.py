# -*- coding: utf-8 -*-
"""生成 100 条 OOF 错误审计表（50 漏检 + 50 假阳性），供人工判断 gold 噪声

输出 CSV（UTF-8-SIG，Excel 可直接打开）：
  idx, kind(miss/fp), type, span_text, context, gold_in_sentence, pred_in_sentence, note
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "outputs/ensemble/soft_fusion_clean4_base.json")


def main():
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    pdj = json.load(open(PRED, encoding="utf-8"))
    pred = [[(int(a), int(b), str(c)) for a, b, c in s] for s in pdj["oof_preds"]]

    misses, fps = [], []
    for s, sample in enumerate(dev):
        text = sample["text"]
        gold = set((int(e[0]), int(e[1]), e[2]) for e in sample.get("entities", []) if len(e) == 3)
        pset = set(pred[s])
        for (a, b, t) in sorted(gold):
            if (a, b, t) not in pset:
                misses.append((s, a, b, t, text))
        for (a, b, t) in sorted(pset):
            if (a, b, t) not in gold:
                fps.append((s, a, b, t, text))

    print("miss:", len(misses), "fp:", len(fps), flush=True)
    dst = os.path.join(ROOT, "outputs/ensemble/error_audit_100.csv")
    with open(dst, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx", "kind", "type", "span_text", "char_span", "context",
                    "gold_in_sentence", "pred_in_sentence", "note"])
        idx = 0
        for kind, pool, n in (("miss", misses, 50), ("fp", fps, 50)):
            # 均匀抽样，覆盖全文
            stepn = max(1, len(pool) // n)
            picked = pool[::stepn][:n]
            for (s, a, b, t, text) in picked:
                span = text[a:b + 1]
                lo, hi = max(0, a - 18), min(len(text), b + 19)
                ctx = text[lo:hi].replace("\n", " ")
                gold_s = " | ".join(f"{x[2]}[{text[x[0]:x[1]+1]}]" for x in sorted(set(
                    (int(e[0]), int(e[1]), e[2]) for e in dev[s].get("entities", []) if len(e) == 3)))
                pred_s = " | ".join(f"{x[2]}[{text[x[0]:x[1]+1]}]" for x in sorted(set(pred[s])))
                w.writerow([idx, kind, t, span, f"{a}-{b}", ctx, gold_s, pred_s, ""])
                idx += 1
    print("saved:", dst, flush=True)


if __name__ == "__main__":
    main()
