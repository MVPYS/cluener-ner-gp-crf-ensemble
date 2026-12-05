#!/usr/bin/env python
"""显存安全的多 checkpoint 集成调优。

与 ensemble_tune.py 相比，本脚本每次只加载一个模型，收集完该模型预测后
立即释放显存，适合 large 模型或超过 4 个 checkpoint 的场景。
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

from scripts.ensemble_multi import (
    WEAK_VOTE_TYPES,
    build_knowledge,
    load_model,
    postprocess,
)
from scripts.ensemble_tune import evaluate_threshold_map
from src.data.dataset import NERDataset
from src.utils.metrics import NERMetrics


WEAK_TYPES = sorted(WEAK_VOTE_TYPES)


def collect_golds(loader):
    golds = []
    for batch in loader:
        for sample_index in range(len(batch["texts"])):
            seq_len = batch["attention_mask"][sample_index].sum().item()
            golds.append(
                NERDataset.bio_to_entities(
                    batch["labels"][sample_index].cpu(), seq_len
                )
            )
    return golds


def collect_one_model(model, loader, device, golds, postprocess_fn):
    entity_sets = []
    metrics = NERMetrics()
    offset = 0
    with torch.no_grad():
        for batch in loader:
            kwargs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "use_knowledge": True,
            }
            kwargs["knowledge_vecs"] = {
                key: value.to(device)
                for key, value in batch["knowledge_vecs"].items()
            }
            outputs = model(**kwargs)
            for sample_index in range(len(batch["texts"])):
                seq_len = batch["attention_mask"][sample_index].sum().item()
                pred = NERDataset.bio_to_entities(
                    outputs["predictions"][sample_index], seq_len
                )
                entity_set = set(
                    postprocess_fn(batch["texts"][sample_index], pred)
                )
                entity_sets.append(entity_set)
                metrics.update(entity_set, golds[offset + sample_index])
            offset += len(batch["texts"])
    return entity_sets, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--output", type=str, default="outputs/ensemble_tune_sequential.json")
    parser.add_argument("--bilstm", action="store_true")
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
    geo = knowledge_sources["geonames"]
    golds = collect_golds(loader)

    all_sets = {}
    per_metrics = {}
    for path in args.checkpoints:
        model = load_model(config, path, knowledge_sources["word_vector"]).to(device)
        entity_sets, metrics = collect_one_model(
            model,
            loader,
            device,
            golds,
            lambda text, entities: postprocess(text, entities, geo),
        )
        all_sets[path] = entity_sets
        per_metrics[path] = metrics
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"collected: {path}")

    individual_f1 = {
        path: per_metrics[path].get_results()["strict"]["f1"]
        for path in args.checkpoints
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
    for sample_index in range(len(golds)):
        sample_counts.append(
            Counter(
                entity
                for model_index in selected_indices
                for entity in all_sets[args.checkpoints[model_index]][sample_index]
            )
        )

    model_count = len(selected_indices)
    strict_majority = model_count // 2 + 1
    weak_majority = max(1, model_count // 2)

    standard = {
        "majority": evaluate_threshold_map(
            sample_counts, golds, {"default": strict_majority}
        ),
        "type_majority": evaluate_threshold_map(
            sample_counts,
            golds,
            {
                "default": strict_majority,
                **{entity_type: weak_majority for entity_type in WEAK_TYPES},
            },
        ),
        "weak_union": evaluate_threshold_map(
            sample_counts,
            golds,
            {
                "default": strict_majority,
                **{entity_type: 1 for entity_type in WEAK_TYPES},
            },
        ),
        "union": evaluate_threshold_map(
            sample_counts, golds, {"default": 1}
        ),
        "intersection": evaluate_threshold_map(
            sample_counts, golds, {"default": model_count}
        ),
    }

    grid_results = []
    for weak_thresholds in product(range(1, model_count + 1), repeat=len(WEAK_TYPES)):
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
        "standard_strategies": standard,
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
