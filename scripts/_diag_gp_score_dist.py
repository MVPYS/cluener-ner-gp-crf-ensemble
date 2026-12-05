# -*- coding: utf-8 -*-
"""检查 GP logit 分布，确定软融合候选 floor"""
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.global_pointer_ner import GlobalPointerNERModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = yaml.safe_load(open(os.path.join(ROOT, "config/config_large_globalpointer.yaml"), encoding="utf-8"))
tok = CharTokenizer.from_model_path(os.path.join(ROOT, cfg["model"]["local_model_path"]))
ds = NERDataset(os.path.join(ROOT, "data/processed/dev.json"), tok, max_seq_length=128)
model = GlobalPointerNERModel(cfg).cuda()
ck = torch.load(os.path.join(ROOT, "outputs/gp_char/seed42/best_model.pt"), map_location="cuda", weights_only=False)
model.load_state_dict(ck.get("model_state_dict", ck), strict=False)
model.eval()

batch = ds.collate_fn([ds[i] for i in range(8)])
with torch.no_grad():
    sc = model._scores(batch["input_ids"].cuda(), batch["attention_mask"].cuda(), None)[0]
sc = sc.float().cpu()
vals = []
for b in range(sc.size(0)):
    L = int(batch["attention_mask"][b].sum())
    for c in range(sc.size(1)):
        m = sc[b, c][1:L, 1:L]
        vals.append(m.flatten())
v = torch.cat(vals)
q = [0.5, 0.9, 0.99, 0.999, 0.9999]
print("total pairs:", v.numel())
for p in q:
    print(f"  p{p*100:6.2f} = {torch.quantile(v, p).item():8.3f}")
print("  max     = %.3f" % v.max().item())
for thr in (0.0, -1, -2, -4, -6):
    print(f"  frac > {thr:5.1f}: {(v > thr).float().mean().item()*100:.3f}%  -> per sample {int((v > thr).sum().item()/8)}")
