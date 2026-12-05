# -*- coding: utf-8 -*-
"""修正 export_candidates.py：数据集需传入 knowledge_sources 才产出 knowledge_vecs"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "export_candidates.py")
t = open(P, encoding="utf-8").read()

old = '''    tok = CharTokenizer.from_model_path(os.path.join(ROOT, mc["local_model_path"]))
    ds = NERDataset(os.path.join(ROOT, "data/processed/dev.json"), tok, max_seq_length=max_len)
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False)
    knowledge = build_knowledge_sources(cfg) if with_k else None'''
new = '''    tok = CharTokenizer.from_model_path(os.path.join(ROOT, mc["local_model_path"]))
    knowledge = build_knowledge_sources(cfg) if with_k else None
    ds = NERDataset(os.path.join(ROOT, "data/processed/dev.json"), tok,
                    max_seq_length=max_len, knowledge_sources=knowledge)
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False)'''

assert old in t, "pattern missing"
t = t.replace(old, new)
open(P, "w", encoding="utf-8").write(t)
print("patched")
