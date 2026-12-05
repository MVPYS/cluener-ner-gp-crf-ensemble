# -*- coding: utf-8 -*-
"""GlobalPointer 评估器：阈值解码 + 严格实体 F1（干净口径，无后处理）"""
import logging

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import NERDataset
from src.utils.metrics import NERMetrics

logger = logging.getLogger(__name__)


def evaluate_gp(model, dataset, config, threshold=0.0):
    model.eval()
    eval_batch_size = config.get("training", {}).get("eval_batch_size", 8)
    loader = DataLoader(
        dataset,
        batch_size=eval_batch_size,
        collate_fn=dataset.collate_fn,
        num_workers=0,
    )
    metrics = NERMetrics()
    total_loss = 0.0
    num_batches = 0
    device = next(model.parameters()).device

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating GP"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
            if "knowledge_vecs" in batch:
                kv = batch["knowledge_vecs"]
                kwargs["knowledge_vecs"] = ({k: v.to(device) for k, v in kv.items()}
                                            if isinstance(kv, dict) else kv.to(device))
            outputs = model(**kwargs)
            if outputs["loss"] is not None:
                total_loss += outputs["loss"].item()
                num_batches += 1
            scores = outputs["scores"]
            for b in range(len(batch["texts"])):
                pred_entities = model.decode(scores[b : b + 1], attention_mask[b], threshold=threshold)
                seq_len = int(attention_mask[b].sum().item())
                gold_entities = NERDataset.bio_to_entities(labels[b].cpu(), seq_len)
                gold_entities = [(s - 1, e - 1, t) for s, e, t in gold_entities]  # 字符坐标对齐
                metrics.update(pred_entities, gold_entities)

    results = metrics.get_results()
    if num_batches > 0:
        results["avg_loss"] = total_loss / num_batches
    metrics.print_results()
    return results
