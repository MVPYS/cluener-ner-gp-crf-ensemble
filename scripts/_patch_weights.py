# -*- coding: utf-8 -*-
"""weighted_vote_oof.py 增加 --weights（逐模型权重，逗号分隔），支持半权重额外成员"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "weighted_vote_oof.py")
t = open(P, encoding="utf-8").read()

old = '''    ap.add_argument("--hetero-w", type=float, default=1.0)'''
new = '''    ap.add_argument("--hetero-w", type=float, default=1.0)
    ap.add_argument("--weights", default="", help="逐模型权重，逗号分隔；给定则覆盖 n-clean/hetero-w")'''
assert old in t
t = t.replace(old, new)

old2 = '''    votes_all = []
    for i in range(n):
        v = defaultdict(float)
        for m in range(n_models):
            w = 1.0 if m < args.n_clean else args.hetero_w
            for sp in cache["preds"][i][m]:
                v[(int(sp[0]), int(sp[1]), sp[2])] += w'''
new2 = '''    if args.weights:
        wlist = [float(x) for x in args.weights.split(",")]
        assert len(wlist) == n_models, f"权重数 {len(wlist)} != 模型数 {n_models}"
    else:
        wlist = [1.0 if m < args.n_clean else args.hetero_w for m in range(n_models)]

    votes_all = []
    for i in range(n):
        v = defaultdict(float)
        for m in range(n_models):
            w = wlist[m]
            for sp in cache["preds"][i][m]:
                v[(int(sp[0]), int(sp[1]), sp[2])] += w'''
assert old2 in t
t = t.replace(old2, new2)

t = t.replace('''    print(f"{os.path.basename(args.cache)} hetero_w={args.hetero_w}: "''',
              '''    print(f"{os.path.basename(args.cache)} w={args.weights or args.hetero_w}: "''')
open(P, "w", encoding="utf-8").write(t)
print("patched")
