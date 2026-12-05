# -*- coding: utf-8 -*-
"""给 soft_fusion_v2.py 增加 --models 子集支持"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "soft_fusion_v2.py")
t = open(P, encoding="utf-8").read()

old_arg = '    ap.add_argument("--n-boot", type=int, default=1000)'
new_arg = '''    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--models", default="", help="GP 子集，逗号分隔；空=全部")'''

old_load = '''    d = load_candidates(args.candidates)
    n = d["n_samples"]'''
new_load = '''    d = load_candidates(args.candidates)
    if args.models:
        keep = [m.strip() for m in args.models.split(",") if m.strip()]
        cols = [i for i, m in enumerate(d["models"]) if m in keep]
        assert cols, "no model matched"
        d["gp"] = d["gp"][:, cols]
        d["models"] = [d["models"][i] for i in cols]
        print("使用模型:", d["models"], flush=True)
    n = d["n_samples"]'''

for old, new in ((old_arg, new_arg), (old_load, new_load)):
    assert old in t, old[:40]
    t = t.replace(old, new)
open(P, "w", encoding="utf-8").write(t)
print("patched")
