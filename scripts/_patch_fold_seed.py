# -*- coding: utf-8 -*-
"""给 oof_vote_k.py 增加 --fold-seed（默认 42），用于折划分敏感性检验"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "oof_vote_k.py")
t = open(P, encoding="utf-8").read()

old = '    ap.add_argument("--n-boot", type=int, default=1000)'
new = ('    ap.add_argument("--n-boot", type=int, default=1000)\n'
       '    ap.add_argument("--fold-seed", type=int, default=42)')
assert old in t
t = t.replace(old, new)

old2 = "    rng = np.random.RandomState(42)"
new2 = "    rng = np.random.RandomState(args.fold_seed)"
assert old2 in t
t = t.replace(old2, new2)
open(P, "w", encoding="utf-8").write(t)
print("patched")
