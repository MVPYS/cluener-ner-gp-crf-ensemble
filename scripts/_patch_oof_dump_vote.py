# -*- coding: utf-8 -*-
"""让 oof_vote_k.py 保存 OOF 预测（供按类型选池使用）"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "oof_vote_k.py")
t = open(P, encoding="utf-8").read()

old = '''    json.dump({"gp_cache": args.gp_cache, "oof_micro": round(micro, 4), "oof_macro": round(macro, 4),'''
new = '''    oof_dump = [[[int(a), int(b), t] for (a, b, t) in sorted(oof[i])] for i in range(n)]
    json.dump({"oof_preds": oof_dump,
               "gp_cache": args.gp_cache, "oof_micro": round(micro, 4), "oof_macro": round(macro, 4),'''
assert old in t, "json.dump 段未匹配"
open(P, "w", encoding="utf-8").write(t.replace(old, new))
print("patched")
