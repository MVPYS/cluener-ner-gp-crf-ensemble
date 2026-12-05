# -*- coding: utf-8 -*-
"""复核"忽略位置"计数：按 key 计 vs 按实体计，给出两种口径与样例"""
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def tkey(t):
    return TYPES.index(t) if t in TYPES else 99


def greedy(cands, keyfn):
    kept, used = [], set()
    for (a, b, t) in sorted(cands, key=keyfn):
        if any(k in used for k in range(a, b + 1)):
            continue
        kept.append((a, b, t))
        used.update(range(a, b + 1))
    return set(kept)


def main():
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    texts = [s["text"] for s in dev]
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3} for s in dev]
    n = len(gold)

    cc = json.load(open(os.path.join(ROOT, "outputs/gp_char/gp_char_pred_cache.json"), encoding="utf-8"))
    crf = json.load(open(os.path.join(ROOT, "outputs/crf_char/crf_char_pred_spans.json"), encoding="utf-8"))
    crf_ps = [{(int(s[0]), int(s[1]), s[2]) for s in crf["preds"][i]} for i in range(n)]
    models = [[{(int(s[0]), int(s[1]), s[2]) for s in cc["preds"][i][m]} for i in range(n)]
              for m in range(cc["n_models"])]

    flat = []
    for i in range(n):
        v = defaultdict(int)
        for m in models:
            for sp in m[i]:
                v[sp] += 1
        for sp in crf_ps[i]:
            v[sp] += 1
        ps = {sp for sp, c in v.items() if c >= 2.75}
        flat.append(greedy(ps, keyfn=lambda x: (-v.get(x, 0), -(x[1] - x[0]), x[0], tkey(x[2]))))

    n_key = 0
    n_entity = 0
    examples = []
    for i in range(n):
        text = texts[i]
        pred_pos = defaultdict(list)
        for (a, b, t) in flat[i]:
            pred_pos[(text[a:b + 1], t)].append((a, b))
        gold_pos = defaultdict(list)
        for (a, b, t) in gold[i]:
            gold_pos[(text[a:b + 1], t)].append((a, b))
        for key, gpos in gold_pos.items():
            if key not in pred_pos:
                continue
            matched_pos = set(gpos) & set(pred_pos[key])
            if not matched_pos:
                # 该 key 下没有任何位置匹配 → 全部 gold 实体都只能靠"忽略位置"得分
                n_key += 1
                n_entity += len(gpos)
                examples.append((i, key[0], key[1], pred_pos[key], gpos))

    print(f"按 (sample, string, type) key 计: {n_key}   ← 我先前的 9/10 属这一口径")
    print(f"按 gold 实体计（同 key 的重复实体都计数）: {n_entity}")
    print("\n样例（前 8 条）:")
    for (i, s, t, pp, gp) in examples[:8]:
        print(f"  sample={i} type={t:<12} str={s!r:<22} pred_pos={pp} gold_pos={gp}")


if __name__ == "__main__":
    main()
