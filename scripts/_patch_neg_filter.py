# -*- coding: utf-8 -*-
"""给 mine_train_negatives.py 增加 surface-form 标注率过滤

规则：对每个候选负例的 surface form，统计 train 中的出现次数 N 与"被标注为实体"的次数 k；
k / N > --min-annot-rate 的负例视为"口径掷硬币区"，剔除。
"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "mine_train_negatives.py")
t = open(P, encoding="utf-8").read()

t = t.replace('''    ap.add_argument("--output", default="outputs/ensemble/train_hard_negatives.json")''',
              '''    ap.add_argument("--output", default="outputs/ensemble/train_hard_negatives.json")
    ap.add_argument("--min-annot-rate", type=float, default=0.2,
                    help="surface form 在 train 中的标注率上限，高于它视为口径噪声并剔除")''')

old = '''    negatives = {}
    total = 0
    for s in range(n):
        common = per_model[0][s] & per_model[1][s] & per_model[2][s]
        neg = [(i, j, ENTITY_TYPES[c]) for (i, j, c) in common if (i, j, ENTITY_TYPES[c]) not in gold[s]]
        if neg:
            negatives[str(s)] = [[int(a), int(b), t] for a, b, t in sorted(neg)]
            total += len(neg)
    print("共识负例:", total, "条，覆盖样本", len(negatives), flush=True)'''

new = '''    # ---- surface form 标注率（决定哪些负例可学、哪些是掷硬币噪声）
    occ_total = {}
    occ_gold = {}
    for s, sample in enumerate(train):
        text = sample["text"]
        gold_surfaces = {}
        for (a, b, t) in gold[s]:
            surface = text[a:b + 1]
            gold_surfaces[surface] = gold_surfaces.get(surface, 0) + 1
        # 统计所有 gold surface 在本句出现次数（近似：字符串计数）
        for surface, cnt in gold_surfaces.items():
            occ_gold[surface] = occ_gold.get(surface, 0) + cnt
            occ_total[surface] = occ_total.get(surface, 0) + max(cnt, text.count(surface))

    raw_total = 0
    negatives = {}
    dropped = 0
    for s in range(n):
        common = per_model[0][s] & per_model[1][s] & per_model[2][s]
        kept = []
        for (i, j, c) in common:
            tname = ENTITY_TYPES[c]
            if (i, j, tname) in gold[s]:
                continue
            raw_total += 1
            surface = train[s]["text"][i:j + 1]
            k = occ_gold.get(surface, 0)
            N = occ_total.get(surface, 0) or max(1, sum(tx["text"].count(surface) for tx in train))
            rate = k / max(N, 1)
            if rate > args.min_annot_rate:
                dropped += 1
                continue
            kept.append((i, j, tname))
        if kept:
            negatives[str(s)] = [[int(a), int(b), t] for a, b, t in sorted(kept)]

    total = sum(len(v) for v in negatives.values())
    print(f"共识负例: 原始 {raw_total} 条 → 标注率过滤后 {total} 条 "
          f"(剔除 {dropped} 条, {dropped/max(raw_total,1)*100:.1f}%)，覆盖样本 {len(negatives)}", flush=True)'''

assert old in t
t = t.replace(old, new)

t = t.replace('''               "meta": {"models": [m[0] for m in MODELS], "rule": "all 3 models logit>=0 and not in gold",
                        "n": n, "total": total}},''',
              '''               "meta": {"models": [m[0] for m in MODELS],
                        "rule": "all 3 models logit>=0, not in gold, surface annot-rate <= threshold",
                        "annot_rate_threshold": args.min_annot_rate,
                        "raw_total": raw_total, "dropped": dropped,
                        "n": n, "total": total}},''')
open(P, "w", encoding="utf-8").write(t)
print("patched")
