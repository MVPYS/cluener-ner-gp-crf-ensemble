# -*- coding: utf-8 -*-
"""异构编码器 CPU 冒烟：tokenizer 1:1 + GP 前向形状 + FGM 目标参数存在性"""
import os
import sys

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from src.data.char_tokenizer import CharTokenizer
from src.model.global_pointer_ner import GlobalPointerNERModel

MODELS = [
    ("MacBERT-large", "data/models/chinese-macbert-large"),
    ("ELECTRA-large-disc", "data/models/chinese-electra-large-discriminator"),
]
TEXT = "腾讯公司推出了新款手机游戏原神"


def main():
    base_cfg = yaml.safe_load(open(os.path.join(
        ROOT, "config/config_large_globalpointer_w03_recipe.yaml"), encoding="utf-8"))

    for name, rel in MODELS:
        path = os.path.join(ROOT, rel)
        print(f"\n=== {name} ===", flush=True)
        # 1) tokenizer
        tok = CharTokenizer.from_model_path(path)
        ids = tok(TEXT, max_length=32, padding="max_length", truncation=True,
                  return_tensors="pt")
        print("  vocab_size:", len(tok.vocab), "| input_ids 前 8:", ids["input_ids"][0][:8].tolist())
        # 2) 模型前向（CPU，无知识向量）
        cfg = {k: (v if k != "model" else dict(v)) for k, v in base_cfg.items()}
        cfg["model"]["local_model_path"] = rel
        cfg["model"]["encoder_name"] = rel
        cfg["model"]["hidden_size"] = 1024
        model = GlobalPointerNERModel(cfg)
        model.eval()
        with torch.no_grad():
            out = model(input_ids=ids["input_ids"],
                        attention_mask=ids["attention_mask"])
        print("  scores 形状:", tuple(out["scores"].shape), "| 期望 [B,10,L,L]")
        # 3) FGM 目标参数
        emb = [n for n, _ in model.named_parameters() if "word_embeddings" in n]
        print("  FGM 可扰动参数:", emb[:1])
        print("  OK" if out["scores"].shape[1] == 10 else "  FAIL")
        del model


if __name__ == "__main__":
    main()
