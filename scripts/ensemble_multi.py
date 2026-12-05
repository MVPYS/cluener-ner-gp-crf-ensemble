#!/usr/bin/env python
"""Multi-checkpoint ensemble evaluation.

Usage:
    python scripts/ensemble_multi.py \
        --checkpoints outputs/multi_seed/seed_42/best_model.pt \
                        outputs/multi_seed/seed_43/best_model.pt \
                        outputs/multi_seed/seed_44/best_model.pt \
        --mode majority
"""
import argparse
import json
import os
import sys
from collections import Counter

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.dataset import NERDataset
from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge
from src.knowledge.gazetteer_client import (
    postprocess_address_entities,
    postprocess_scene_entities,
)
from src.model.ner_model import NERModel
from src.utils.metrics import NERMetrics

WEAK_VOTE_TYPES = {"address", "scene", "position", "government", "organization", "game"}


def build_knowledge(config):
    sources = {}
    sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
        embedding_path=config["model"]["word_embed_path"],
        embedding_dim=config["model"]["word_embed_dim"],
    )
    sources["hownet"] = HowNetKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
        max_sememe_vocab=config["model"]["max_sememe_vocab"],
        sememe_dim=config["model"]["sememe_dim"],
    )
    sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
    )
    sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=config["model"]["geonames_data_dir"],
        knowledge_dim=config["model"]["geonames_dim"],
        cache_path=config["model"]["geonames_cache"],
    )
    if config["model"].get("openconcepts_enabled", True):
        sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)
    return sources


def load_model(config, path, knowledge):
    model = NERModel(config, knowledge=knowledge)
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def postprocess(text, entities, geo):
    entities = postprocess_address_entities(text, entities, NERDataset.ID2ENTITY, geo)
    return postprocess_scene_entities(
        text, entities, NERDataset.ID2ENTITY, geo, add_missing=True
    )


def vote(entity_sets, mode):
    counts = Counter(e for entity_set in entity_sets for e in entity_set)
    if mode == "intersection":
        threshold = len(entity_sets)
    elif mode == "union":
        threshold = 1
    elif mode == "type_majority":
        def threshold_for(etype):
            if etype in WEAK_VOTE_TYPES:
                return max(1, len(entity_sets) // 2)
            return len(entity_sets) // 2 + 1
        return [
            e for e, count in counts.items()
            if count >= threshold_for(e[2])
        ]
    else:
        threshold = len(entity_sets) // 2 + 1
    return [e for e, count in counts.items() if count >= threshold]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--mode", choices=["majority", "type_majority", "intersection", "union"], default="majority")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bilstm", action="store_true",
                        help="按 BiLSTM 模型架构加载 checkpoint")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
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

    metrics = {path: NERMetrics() for path in args.checkpoints}
    per_sample_sets = []
    golds = []

    with torch.no_grad():
        for batch in loader:
            kwargs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "use_knowledge": True,
            }
            kwargs["knowledge_vecs"] = {
                k: v.to(device) for k, v in batch["knowledge_vecs"].items()
            }
            per_model_sets = [[] for _ in models]
            for mi, model in enumerate(models):
                outputs = model(**kwargs)
                for b in range(len(batch["texts"])):
                    seq_len = batch["attention_mask"][b].sum().item()
                    pred = NERDataset.bio_to_entities(outputs["predictions"][b], seq_len)
                    per_model_sets[mi].append(set(postprocess(batch["texts"][b], pred, geo)))

            for b in range(len(batch["texts"])):
                seq_len = batch["attention_mask"][b].sum().item()
                gold = NERDataset.bio_to_entities(batch["labels"][b].cpu(), seq_len)
                sets = [per_model_sets[mi][b] for mi in range(len(models))]
                for mi, entity_set in enumerate(sets):
                    metrics[args.checkpoints[mi]].update(entity_set, gold)
                per_sample_sets.append(sets)
                golds.append(gold)

    f1_by_path = {
        path: metrics[path].get_results()["strict"]["f1"]
        for path in args.checkpoints
    }
    selected_paths = sorted(args.checkpoints, key=lambda p: f1_by_path[p], reverse=True)
    if args.top_k:
        selected_paths = selected_paths[:args.top_k]
    selected_indices = [args.checkpoints.index(p) for p in selected_paths]

    ensemble_metrics = NERMetrics()
    for sample_sets, gold in zip(per_sample_sets, golds):
        selected_sets = [sample_sets[i] for i in selected_indices]
        ensemble_metrics.update(vote(selected_sets, args.mode), gold)

    print("\n" + "=" * 70)
    print("Multi-checkpoint ensemble")
    print("=" * 70)
    for path in args.checkpoints:
        r = metrics[path].get_results()["strict"]
        print(f"{path}: F1={r['f1']:.4f} P={r['precision']:.4f} R={r['recall']:.4f}")
    print(f"selected({len(selected_paths)}): {selected_paths}")
    er = ensemble_metrics.get_results()["strict"]
    print(f"ensemble[{args.mode}]: F1={er['f1']:.4f} P={er['precision']:.4f} R={er['recall']:.4f}")

    result = {
        "mode": args.mode,
        "checkpoints": args.checkpoints,
        "selected_checkpoints": selected_paths,
        "per_checkpoint_f1": {path: f1_by_path[path] for path in args.checkpoints},
        "ensemble": ensemble_metrics.get_results(),
        "per_checkpoint": {path: metrics[path].get_results() for path in args.checkpoints},
    }
    out_path = os.path.join("outputs", "ensemble_multi_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
