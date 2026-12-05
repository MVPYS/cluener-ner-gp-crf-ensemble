"""评估器
BERT + CRF 序列标注评估：BIO 解码 → (start, end, type) → 指标
"""
import logging
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.metrics import NERMetrics
from src.data.dataset import NERDataset
from src.knowledge.gazetteer_client import (
    postprocess_address_entities,
    postprocess_scene_entities,
)

logger = logging.getLogger(__name__)


class Evaluator:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def evaluate(self, dataset, threshold=0.1, add_missing_scene=False):
        self.model.eval()
        knowledge_sources = getattr(dataset, "knowledge_sources", {}) or {}
        geo_knowledge = knowledge_sources.get("geonames")
        # 干净评估开关: training.no_postprocess_eval=true 时跳过 address/scene 后处理规则
        apply_postprocess = not self.config.get("training", {}).get(
            "no_postprocess_eval", False
        )
        loader = DataLoader(
            dataset,
            batch_size=self.config.get("training", {}).get("eval_batch_size", 32),
            collate_fn=dataset.collate_fn,
            num_workers=0,
        )

        metrics = NERMetrics()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in tqdm(loader, desc="Evaluating"):
                has_knowledge = "knowledge_vecs" in batch
                kwargs = {
                    "input_ids": batch["input_ids"].to(self.device),
                    "attention_mask": batch["attention_mask"].to(self.device),
                    "labels": batch["labels"].to(self.device),
                    "use_knowledge": has_knowledge,
                }
                if has_knowledge:
                    kv = batch["knowledge_vecs"]
                    if isinstance(kv, dict):
                        kwargs["knowledge_vecs"] = {k: v.to(self.device) for k, v in kv.items()}
                    else:
                        kwargs["knowledge_vecs"] = kv.to(self.device)
                    
                outputs = self.model(**kwargs)

                if outputs["loss"] is not None:
                    total_loss += outputs["loss"].item()
                    num_batches += 1

                for b in range(len(batch["texts"])):
                    pred_tags = outputs["predictions"][b]
                    seq_len = batch["attention_mask"][b].sum().item()
                    pred_entities = NERDataset.bio_to_entities(pred_tags, seq_len)
                    text = batch["texts"][b]
                    if apply_postprocess:
                        # address 后处理规则
                        pred_entities = postprocess_address_entities(
                            text, pred_entities, NERDataset.ID2ENTITY, geo_knowledge
                        )
                        pred_entities = postprocess_scene_entities(
                            text, pred_entities, NERDataset.ID2ENTITY, geo_knowledge,
                            add_missing=add_missing_scene,
                        )
                    gold_labels = batch["labels"][b]
                    gold_entities = NERDataset.bio_to_entities(gold_labels.cpu(), seq_len)
                    metrics.update(pred_entities, gold_entities)

        results = metrics.get_results()
        if num_batches > 0:
            results["avg_loss"] = total_loss / num_batches

        metrics.print_results()
        return results
