# -*- coding: utf-8 -*-
"""冒烟：验证 save_final 能真正落盘（16 条 dev 样本、1 epoch）"""
import json
import os
import sys

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.ner_model import NERModel
from src.training.trainer import Trainer


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config/config_large_clean_crf_fp32_final4.yaml"),
                              encoding="utf-8"))
    cfg["training"].update({
        "num_epochs": 1, "output_dir": "outputs/_smoke_final",
        "log_dir": "outputs/_smoke_final", "save_final": True,
        "eval_steps": 10 ** 9, "early_stopping_patience": 0, "train_batch_size": 2,
        "gradient_accumulation_steps": 1,
    })
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))[:16]
    tmp = os.path.join(ROOT, "data/processed/_smoke_final.json")
    json.dump(dev, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)

    tok = CharTokenizer.from_model_path(os.path.join(ROOT, cfg["model"]["local_model_path"]))
    ds = NERDataset(tmp, tok, max_seq_length=128)
    model = NERModel(cfg).cuda()
    tr = Trainer(model, cfg)
    tr.train(ds)
    p = os.path.join(ROOT, "outputs/_smoke_final/final_model.pt")
    print("final_model.pt 存在:", os.path.exists(p), "| 大小 MB:",
          round(os.path.getsize(p) / 1024 / 1024, 1) if os.path.exists(p) else None)
    os.remove(tmp)
    print("SMOKE_OK" if os.path.exists(p) else "SMOKE_FAIL")


if __name__ == "__main__":
    main()
