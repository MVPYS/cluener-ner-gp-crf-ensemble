# -*- coding: utf-8 -*-
"""调试候选生成：检查 _scores 输出与 topk 选择"""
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

batch = ds.collate_fn([ds[i] for i in range(2)])
mask = batch["attention_mask"]
with torch.no_grad():
    sc = model._scores(batch["input_ids"].cuda(), mask.cuda(), None)[0]
sc = sc.float().cpu()
print("shape:", tuple(sc.shape))
for b in range(2):
    L = int(mask[b].sum())
    print(f"sample {b}: valid_len={L}")
    for c in range(3):
        m = sc[b, c]
        print(f"  type{c}: min={m.min():.2f} max={m.max():.2f} valid_region_max={m[1:L,1:L].max():.2f} "
              f"count(>0.0)={int((m > 0).sum())} count(>-1e8)={(m > -1e8).sum().item()}")
