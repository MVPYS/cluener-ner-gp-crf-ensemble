# -*- coding: utf-8 -*-
"""修正硬负例类型映射：NERDataset.ENTITY2ID -> head index (id-1)"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "src", "training", "gp_trainer.py")
t = open(P, encoding="utf-8").read()

old = '''                    c = self.model.ENT2ID.get(tname) if hasattr(self.model, "ENT2ID") else None
                    if c is None:
                        continue'''
new = '''                    from src.data.dataset import NERDataset as _ND
                    _tid = _ND.ENTITY2ID.get(tname)
                    if _tid is None:
                        continue
                    c = int(_tid) - 1'''

assert old in t, "pattern missing"
t = t.replace(old, new)
open(P, "w", encoding="utf-8").write(t)
print("patched")
