#!/usr/bin/env python
"""Intersection 集成评估（NERDataset 标准路径）
加载两个模型（best + SWA），取预测交集，评估。
用法: python scripts/ensemble_intersect.py --checkpoint1 outputs/best_model.pt --checkpoint2 outputs/swa_model.pt
"""
import os, sys, json, argparse, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def load_model_and_data(config, checkpoint_path, knowledge_sources, tokenizer):
    import yaml, torch
    from src.model.ner_model import NERModel
    from src.data.dataset import NERDataset

    wv = knowledge_sources.get("word_vector") if knowledge_sources else None
    model = NERModel(config, knowledge=wv)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    data_path = os.path.join(config["data"]["processed_dir"], "dev.json")
    dataset = NERDataset(
        data_path=data_path, tokenizer=tokenizer,
        max_seq_length=config["training"]["max_seq_length"],
        knowledge=wv,
        knowledge_sources=knowledge_sources,
    )
    return model, dataset, device


def predict_all(model, dataset, device):
    from torch.utils.data import DataLoader
    from src.data.dataset import NERDataset
    from src.knowledge.gazetteer_client import postprocess_address_entities

    loader = DataLoader(dataset, batch_size=32, collate_fn=dataset.collate_fn, num_workers=0)
    all_preds = []
    all_golds = []
    all_texts = []

    with torch.no_grad():
        for batch in loader:
            has_knowledge = "knowledge_vecs" in batch
            kwargs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "labels": batch["labels"].to(device),
                "use_knowledge": has_knowledge,
            }
            if has_knowledge:
                kv = batch["knowledge_vecs"]
                if isinstance(kv, dict):
                    kwargs["knowledge_vecs"] = {k: v.to(device) for k, v in kv.items()}
                else:
                    kwargs["knowledge_vecs"] = kv.to(device)

            outputs = model(**kwargs)

            for b in range(len(batch["texts"])):
                pred_tags = outputs["predictions"][b]
                seq_len = batch["attention_mask"][b].sum().item()
                pred_entities = NERDataset.bio_to_entities(pred_tags, seq_len)
                text = batch["texts"][b]
                pred_entities = postprocess_address_entities(text, pred_entities, NERDataset.ID2ENTITY)

                gold_labels = batch["labels"][b]
                gold_entities = NERDataset.bio_to_entities(gold_labels.cpu(), seq_len)

                all_preds.append(pred_entities)
                all_golds.append(gold_entities)
                all_texts.append(text)

    return all_preds, all_golds, all_texts


def compute_intersection(preds1, preds2):
    """取两个预测列表的交集"""
    intersection = []
    for p1, p2 in zip(preds1, preds2):
        set1 = set(p1)
        set2 = set(p2)
        intersection.append(list(set1 & set2))
    return intersection


def main():
    parser = argparse.ArgumentParser(description="Intersection Ensemble Eval (NERDataset路径)")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint1", type=str, required=True, help="主模型 checkpoint (e.g. best_model.pt)")
    parser.add_argument("--checkpoint2", type=str, required=True, help="辅助模型 checkpoint (e.g. swa_model.pt)")
    parser.add_argument("--no-knowledge", action="store_true")
    args = parser.parse_args()

    import yaml
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    from transformers import AutoTokenizer
    from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge
    from src.utils.metrics import NERMetrics

    # 构建知识词表
    knowledge_sources = None
    if not args.no_knowledge:
        knowledge_sources = {}
        knowledge_sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
            embedding_path=config["model"].get("word_embed_path", "data/models/cc.zh.300.vec"),
            embedding_dim=config["model"].get("word_embed_dim", 300),
        )
        knowledge_sources["hownet"] = HowNetKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
            max_sememe_vocab=config["model"].get("max_sememe_vocab", 5000),
            sememe_dim=config["model"].get("sememe_dim", 64),
        )
        knowledge_sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(
            config["data"]["processed_dir"],
        )

    # 加载 Tokenizer
    local_path = config["model"].get("local_model_path", "data/models/bert-base-chinese")
    if os.path.exists(os.path.join(local_path, "vocab.txt")):
        tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            config["model"]["encoder_name"],
            local_files_only=config["model"].get("local_files_only", True),
        )

    # 加载两个模型 + 数据
    logger.info("Loading model 1: %s", args.checkpoint1)
    model1, dataset1, device = load_model_and_data(config, args.checkpoint1, knowledge_sources, tokenizer)
    logger.info("Loading model 2: %s", args.checkpoint2)
    model2, dataset2, _ = load_model_and_data(config, args.checkpoint2, knowledge_sources, tokenizer)

    logger.info("Evaluating model 1...")
    preds1, golds, texts = predict_all(model1, dataset1, device)
    logger.info("Evaluating model 2...")
    preds2, _, _ = predict_all(model2, dataset2, device)

    # Intersection
    preds_intersect = compute_intersection(preds1, preds2)

    # 评估三种策略
    metrics1 = NERMetrics()
    metrics2 = NERMetrics()
    metrics_inter = NERMetrics()

    for p1, p2, pi, g in zip(preds1, preds2, preds_intersect, golds):
        metrics1.update(p1, g)
        metrics2.update(p2, g)
        metrics_inter.update(pi, g)

    print("\n" + "=" * 60)
    print("Intersection 集成评估 (NERDataset 标准路径)")
    print("=" * 60)

    r1 = metrics1.get_results()
    r2 = metrics2.get_results()
    ri = metrics_inter.get_results()

    print(f"\n模型1 ({os.path.basename(args.checkpoint1)}): Strict F1={r1['strict']['f1']:.4f}")
    print(f"模型2 ({os.path.basename(args.checkpoint2)}): Strict F1={r2['strict']['f1']:.4f}")
    print(f"Intersection:        Strict F1={ri['strict']['f1']:.4f}  "
          f"(vs 模型1: {ri['strict']['f1'] - r1['strict']['f1']:+.4f})")

    print("\nPer-type (Intersection vs 模型1):")
    for etype in sorted(ri["per_type"].keys()):
        diff = ri["per_type"][etype]["f1"] - r1["per_type"][etype]["f1"]
        marker = "▲" if diff > 0.001 else ("▼" if diff < -0.001 else "—")
        print(f"  {etype:15s}: {ri['per_type'][etype]['f1']:.4f} {marker} {diff:+.4f}")

    # 保存集成模型
    from src.ensemble_model import EnsembleModel
    output_path = "outputs/ensemble_intersect.pt"
    logger.info("Saving ensemble model: %s", output_path)
    ensemble = EnsembleModel(
        args.checkpoint1, args.checkpoint2, config,
        strategy="intersection",
        knowledge_sources=knowledge_sources, tokenizer=tokenizer,
    )
    ensemble.save(output_path)

    # 保存结果
    result = {
        "model1": {"name": os.path.basename(args.checkpoint1), "strict": r1["strict"]},
        "model2": {"name": os.path.basename(args.checkpoint2), "strict": r2["strict"]},
        "intersection": {"strict": ri["strict"], "per_type": ri["per_type"]},
    }
    print("\n" + json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import torch
    main()
