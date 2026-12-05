# -*- coding: utf-8 -*-
"""导出 CRF 模型在 dev 上的 span 预测（供跨架构集成使用）

输出格式与 gp_char_pred_cache.json 的单模型预测一致：
    [[[start, end, type], ...], ...]   # 每个样本一组 span（字符坐标，含端点）

用法（在 NER-Knowledge-Enhancement 目录下）：
    python scripts/crf_predict_spans.py --config config/config_large_clean_crf.yaml ^
        --checkpoint outputs/crf_char/seed42/best_model.pt --output outputs/crf_char/crf_char_pred_spans.json
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
import argparse
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config_large_clean_crf.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    local_path = config["model"].get("local_model_path", "data/models/chinese-roberta-wwm-ext-large")
    tokenizer = CharTokenizer.from_model_path(local_path)
    data_path = args.data or os.path.join(config["data"]["processed_dir"], "dev.json")
    dataset = NERDataset(data_path=data_path, tokenizer=tokenizer,
                         max_seq_length=config["training"]["max_seq_length"])
    loader = DataLoader(dataset, batch_size=config["training"].get("eval_batch_size", 8),
                        collate_fn=dataset.collate_fn, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from src.model.ner_model import NERModel
    model = NERModel(config, knowledge=None)
    ck = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()

    all_preds = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="CRF 预测"):
            kwargs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "use_knowledge": False,
            }
            outputs = model(**kwargs)
            for b in range(len(batch["texts"])):
                seq_len = int(batch["attention_mask"][b].sum().item())
                tags = outputs["predictions"][b]
                ents = NERDataset.bio_to_entities(tags, seq_len)
                # token 坐标（含 [CLS] 偏移）→ 字符坐标
                spans = [[int(s) - 1, int(e) - 1, t] for s, e, t in ents]
                all_preds.append(spans)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"checkpoint": os.path.abspath(args.checkpoint), "n_samples": len(all_preds),
                   "preds": all_preds}, f, ensure_ascii=False)
    print(f"已保存 {len(all_preds)} 个样本的 CRF 预测 -> {args.output}")


if __name__ == "__main__":
    main()
