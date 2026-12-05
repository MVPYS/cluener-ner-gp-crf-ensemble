#!/usr/bin/env python
"""现有 checkpoint 的集成策略快速调优。

不重新训练模型，只在 dev 上收集所有子模型预测，然后搜索：
1. majority / type_majority / union / intersection / weak_union
2. 弱类型逐类型投票阈值组合
3. top-k checkpoint 选择

用法示例：
python scripts/ensemble_tune.py \
  --checkpoints outputs/multi_seed/seed_101/best_model.pt \
                 outputs/multi_seed/seed_104/best_model.pt \
                 outputs/multi_seed/seed_104/ema_model.pt \
                 outputs/multi_seed/seed_102/best_model.pt \
  --top-k 4 \
  --output outputs/ensemble_tune_4_model.json
"""
import argparse
import json
import os
import sys
from collections import Counter
from itertools import product

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from scripts.ensemble_multi import (
    WEAK_VOTE_TYPES,
    build_knowledge,
    load_model,
    postprocess,
)
from src.data.dataset import NERDataset
from src.utils.metrics import NERMetrics


WEAK_TYPES = sorted(WEAK_VOTE_TYPES)


def evaluate_predictions(pred_lists, golds):
    """直接统计严格匹配 micro F1 和逐类型 F1。"""
    tp = fp = fn = 0
    per_type = {t: {"tp": 0, "fp": 0, "fn": 0} for t in NERDataset.ID2ENTITY.values()}

    for pred, gold in zip(pred_lists, golds):
        pred_set = set(pred)
        gold_set = set(gold)
        correct = pred_set & gold_set
        false_pos = pred_set - gold_set
        false_neg = gold_set - pred_set
        tp += len(correct)
        fp += len(false_pos)
        fn += len(false_neg)

        for entity in correct:
            if entity[2] in per_type:
                per_type[entity[2]]["tp"] += 1
        for entity in false_pos:
            if entity[2] in per_type:
                per_type[entity[2]]["fp"] += 1
        for entity in false_neg:
            if entity[2] in per_type:
                per_type[entity[2]]["fn"] += 1

    def f1_for(counts):
        p = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else 0.0
        r = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": p, "recall": r, "f1": f}

    results = {
        "strict": f1_for({"tp": tp, "fp": fp, "fn": fn}),
        "per_type": {t: f1_for(per_type[t]) for t in per_type},
    }
    return results


def threshold_vote(sample_counts, thresholds):
    """按逐类型阈值投票。thresholds 中缺省类型使用 default。"""
    predictions = []
    for counts in sample_counts:
        pred = []
        for entity, count in counts.items():
            if count >= thresholds.get(entity[2], thresholds["default"]):
                pred.append(entity)
        predictions.append(pred)
    return predictions


def evaluate_threshold_map(sample_counts, golds, thresholds):
    predictions = threshold_vote(sample_counts, thresholds)
    return evaluate_predictions(predictions, golds)


def collect_predictions(models, loader, device, checkpoints, postprocess_fn):
    per_sample_sets = []
    golds = []
    per_metrics = [NERMetrics() for _ in checkpoints]

    with torch.no_grad():
        for batch in loader:
            kwargs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "use_knowledge": True,
            }
            kwargs["knowledge_vecs"] = {
                key: value.to(device) for key, value in batch["knowledge_vecs"].items()
            }

            per_model_sets = [[] for _ in models]
            for model_index, model in enumerate(models):
                outputs = model(**kwargs)
                for sample_index in range(len(batch["texts"])):
                    seq_len = batch["attention_mask"][sample_index].sum().item()
                    pred = NERDataset.bio_to_entities(
                        outputs["predictions"][sample_index], seq_len
                    )
                    entity_set = set(
                        postprocess_fn(batch["texts"][sample_index], pred)
                    )
                    per_model_sets[model_index].append(entity_set)

            for sample_index in range(len(batch["texts"])):
                seq_len = batch["attention_mask"][sample_index].sum().item()
                gold = NERDataset.bio_to_entities(
                    batch["labels"][sample_index].cpu(), seq_len
                )
                sets = [
                    per_model_sets[model_index][sample_index]
                    for model_index in range(len(models))
                ]
                for model_index, entity_set in enumerate(sets):
                    per_metrics[model_index].update(entity_set, gold)
                per_sample_sets.append(sets)
                golds.append(gold)

    return per_sample_sets, golds, per_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--output", type=str, default="outputs/ensemble_tune_results.json")
    parser.add_argument("--bilstm", action="store_true",
                        help="按 BiLSTM 模型架构加载 checkpoint")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.bilstm:
        config["model"]["bilstm_enabled"] = True

    knowledge_sources = build_knowledge(config)
    tokenizer = AutoTokenizer.from_pretrained(
        config["model"]["local_model_path"], local_files_only=True
    )
    data_path = args.data or os.path.join(config["data"]["processed_dir"], "dev.json")
    dataset = NERDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        max_seq_length=config["training"]["max_seq_length"],
        knowledge=knowledge_sources["word_vector"],
        knowledge_sources=knowledge_sources,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        collate_fn=dataset.collate_fn,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [
        load_model(config, path, knowledge_sources["word_vector"]).to(device)
        for path in args.checkpoints
    ]
    geo = knowledge_sources["geonames"]

    per_sample_sets, golds, per_metrics = collect_predictions(
        models,
        loader,
        device,
        args.checkpoints,
        lambda text, entities: postprocess(text, entities, geo),
    )

    individual_f1 = {
        path: per_metrics[index].get_results()["strict"]["f1"]
        for index, path in enumerate(args.checkpoints)
    }
    selected_indices = list(range(len(args.checkpoints)))
    if args.top_k:
        ordered = sorted(
            range(len(args.checkpoints)),
            key=lambda index: individual_f1[args.checkpoints[index]],
            reverse=True,
        )
        selected_indices = ordered[: args.top_k]

    sample_counts = []
    for sample_sets in per_sample_sets:
        sample_counts.append(
            Counter(
                entity
                for index in selected_indices
                for entity in sample_sets[index]
            )
        )

    model_count = len(selected_indices)
    strict_majority = model_count // 2 + 1
    weak_majority = max(1, model_count // 2)

    standard = {}
    standard["majority"] = evaluate_threshold_map(
        sample_counts, golds, {"default": strict_majority}
    )
    standard["type_majority"] = evaluate_threshold_map(
        sample_counts,
        golds,
        {
            "default": strict_majority,
            **{entity_type: weak_majority for entity_type in WEAK_TYPES},
        },
    )
    standard["weak_union"] = evaluate_threshold_map(
        sample_counts,
        golds,
        {
            "default": strict_majority,
            **{entity_type: 1 for entity_type in WEAK_TYPES},
        },
    )
    standard["union"] = evaluate_threshold_map(
        sample_counts, golds, {"default": 1}
    )
    standard["intersection"] = evaluate_threshold_map(
        sample_counts, golds, {"default": model_count}
    )

    threshold_choices = range(1, model_count + 1)
    grid_results = []
    for weak_thresholds in product(threshold_choices, repeat=len(WEAK_TYPES)):
        thresholds = {"default": strict_majority}
        thresholds.update(dict(zip(WEAK_TYPES, weak_thresholds)))
        result = evaluate_threshold_map(sample_counts, golds, thresholds)
        grid_results.append(
            {
                "thresholds": thresholds,
                "strict": result["strict"],
                "per_type": result["per_type"],
            }
        )

    grid_results.sort(key=lambda item: item["strict"]["f1"], reverse=True)

    output = {
        "checkpoints": args.checkpoints,
        "selected_indices": selected_indices,
        "model_count": model_count,
        "per_checkpoint_f1": individual_f1,
        "standard_strategies": {
            name: result for name, result in standard.items()
        },
        "top_grid": grid_results[:20],
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2)

    print("\nIndividual checkpoint strict F1:")
    for path, f1 in individual_f1.items():
        print(f"  {path}: {f1:.4f}")
    print("\nStandard strategies:")
    for name, result in standard.items():
        print(f"  {name}: {result['strict']['f1']:.4f}")
    print("\nBest threshold grid:")
    for item in grid_results[:5]:
        weak = {key: value for key, value in item["thresholds"].items() if key != "default"}
        print(f"  F1={item['strict']['f1']:.4f} thresholds={weak}")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
