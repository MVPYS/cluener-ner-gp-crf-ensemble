# -*- coding: utf-8 -*-
"""给 make_submission_ensemble.py 增加 --members（可配置 GP 成员），避免改代码"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "make_submission_ensemble.py")
t = open(P, encoding="utf-8").read()

old = '''    ap.add_argument("--out", required=True)'''
new = '''    ap.add_argument("--out", required=True)
    ap.add_argument("--members", nargs="+", default=None,
                    help="GP 成员，形如 config::ckpt::1（1=需要知识向量）")'''
assert old in t
t = t.replace(old, new)

old2 = '''    preds_per_model = []
    for cfg_rel, ckpt_rel, with_k in GP_MEMBERS:'''
new2 = '''    members = GP_MEMBERS
    if args.members:
        members = []
        for spec in args.members:
            cfg_rel, ckpt_rel, flag = spec.split("::")
            members.append((cfg_rel, ckpt_rel, bool(int(flag))))
        print(f"使用 {len(members)} 个 GP 成员", flush=True)

    preds_per_model = []
    for cfg_rel, ckpt_rel, with_k in members:'''
assert old2 in t
t = t.replace(old2, new2)
open(P, "w", encoding="utf-8").write(t)
print("patched")
