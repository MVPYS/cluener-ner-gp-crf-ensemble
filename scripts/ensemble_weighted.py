#!/usr/bin/env python
"""加权集成评估
基于 best_model.pt 和 ema_model.pt 的 per-type F1 表现，
对每个实体类型使用不同权重融合两个模型的预测。

策略:
  1. Oracle 加权: 根据已知 per-type F1 优势选择模型
  2. 软投票: 两个模型的 BIO 标签 logits 取均值后解码
  3. 自适应交集: 对 EMA 优势类型取交集，对 best 优势类型用 best

用法: python scripts/ensemble_weighted.py
"""
import os, sys, json, argparse, logging
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

import math
import torch
from torch.utils.data import DataLoader


# 基于评估结果的 per-type 决策: EMA 在哪些类型上优于 best
# best > EMA: name, book, government, address, game
# EMA > best: organization, scene, company, movie, position
EMA_BETTER_TYPES = {"organization", "scene", "company", "movie", "position"}
BEST_BETTER_TYPES = {"name", "book", "government", "address", "game"}


def load_model_and_data(config, checkpoint_path, knowledge_sources, tokenizer):
    import yaml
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
        knowledge=wv, knowledge_sources=knowledge_sources,
    )
    return model, dataset, device


def predict_with_emissions(model, dataset, device):
    """返回每个样本的 emissions 和 predictions"""
    from src.data.dataset import NERDataset
    from src.knowledge.gazetteer_client import (
        postprocess_address_entities,
        postprocess_scene_entities,
    )

    loader = DataLoader(dataset, batch_size=32, collate_fn=dataset.collate_fn, num_workers=0)
    all_preds = []
    all_emissions = []
    all_golds = []
    all_texts = []
    all_seq_lens = []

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
                pred_entities = postprocess_scene_entities(
                    text, pred_entities, NERDataset.ID2ENTITY
                )

                gold_labels = batch["labels"][b]
                gold_entities = NERDataset.bio_to_entities(gold_labels.cpu(), seq_len)

                all_preds.append(pred_entities)
                all_emissions.append(outputs["emissions"][b, :seq_len].cpu())
                all_golds.append(gold_entities)
                all_texts.append(text)
                all_seq_lens.append(seq_len)

    return all_preds, all_emissions, all_golds, all_texts, all_seq_lens


def soft_voting_decode(emissions1, emissions2, seq_len, crf, device):
    """软投票: 两个模型的 logits 在 log-space 取均值后用 CRF Viterbi 解码

    Args:
        emissions1, emissions2: [seq_len, num_labels] 两个模型的 emissions (logits)
        seq_len: 实际序列长度
        crf: CRF 解码器
        device: torch device

    原理: 对 log_softmax 后的对数概率做 logsumexp 平均，等价于在概率空间做算术平均，
          然后作为新 emissions 送入 CRF 解码。
    """
    num_labels = emissions1.shape[-1]
    # 截断到实际序列长度
    e1 = emissions1[:seq_len].to(device)
    e2 = emissions2[:seq_len].to(device)
    
    # 转为 log-probabilities
    lp1 = torch.log_softmax(e1, dim=-1)  # [seq_len, num_labels]
    lp2 = torch.log_softmax(e2, dim=-1)
    
    # Log-space 平均: log( (exp(lp1) + exp(lp2)) / 2 )
    stacked = torch.stack([lp1, lp2], dim=0)  # [2, seq_len, num_labels]
    avg_logp = torch.logsumexp(stacked, dim=0) - math.log(2.0)  # [seq_len, num_labels]
    
    avg_logp = avg_logp.unsqueeze(0)  # [1, seq_len, num_labels]
    mask = torch.ones(1, seq_len, dtype=torch.bool, device=device)
    return crf.decode(avg_logp, mask)[0]



def adaptive_ensemble(preds1, preds2, emissions1, emissions2, seq_lens, entity_id_map):
    """自适应集成: 按实体置信度自适应选择策略
    
    策略:
    - 两模型都预测且 overlap IoU > 0.5 → Intersection (高精度)
    - 仅一个模型预测 → 采用该模型的预测 (覆盖稀有实体)
    - 两模型预测但严格不一致 → 选 emission score 更高的
    
    按类型分别处理，弱类型(address/scene)偏向 union
    """
    WEAK_TYPES = {"address", "scene", "government"}
    
    ensemble = []
    for i, (p1, p2, e1, e2, sl) in enumerate(zip(preds1, preds2, emissions1, emissions2, seq_lens)):
        set1 = {(s, e, t) for s, e, t in p1}
        set2 = {(s, e, t) for s, e, t in p2}
        result = set()
        
        # 完全匹配的直接加入
        exact = set1 & set2
        result |= exact
        
        # 处理不一致的预测
        remaining1 = set1 - exact
        remaining2 = set2 - exact
        
        # 对于每个剩余实体，计算 emission 置信度
        def entity_score(s, e, t, emissions):
            """取实体 span 的平均 logit"""
            if sl == 0:
                return 0.0
            eid = entity_id_map.get(t, 0)
            if eid == 0:
                return 0.0
            b_tag = 2 * eid - 1  # B-X
            if s >= sl or e >= sl:
                return 0.0
            span_emissions = emissions[s:e+1, :]
            # 取该实体类型的 logit 均值
            scores = span_emissions[:, b_tag].mean().item()
            return scores
        
        # 按类型分组处理
        for etype in WEAK_TYPES:
            type_rem1 = {e for e in remaining1 if e[2] == etype}
            type_rem2 = {e for e in remaining2 if e[2] == etype}
            # 弱类型: 偏向 union（宁可多召回）
            result |= type_rem1 | type_rem2
        
        # 强类型 (name, org, company, etc.): 选置信度高的
        for e in remaining1 | remaining2:
            etype = e[2]
            if etype in WEAK_TYPES:
                continue  # already handled
            s, e_idx, t = e
            # 找 overlap 的实体
            overlap1 = [p for p in remaining1 if p[2] == t and max(p[0], s) <= min(p[1], e_idx)]
            overlap2 = [p for p in remaining2 if p[2] == t and max(p[0], s) <= min(p[1], e_idx)]
            
            if overlap1 and overlap2:
                # 两模型都有预测，选 score 高的
                best_ent = max(overlap1 + overlap2, key=lambda x: entity_score(x[0], x[1], x[2], e1 if x in overlap1 else e2))
                result.add(best_ent)
            elif overlap1:
                result.add(overlap1[0])
            elif overlap2:
                result.add(overlap2[0])
        
        ensemble.append(list(result))
    
    return ensemble


def weighted_entity_ensemble(preds1, preds2, entity_id_map):
    """
    加权集成: 对 EMA 优势类型用 EMA 的预测, 对 best 优势类型用 best 的预测,
    两者都有的类型取交集。
    """
    from src.data.dataset import NERDataset
    
    ensemble = []
    for p1, p2 in zip(preds1, preds2):
        set1 = set(p1)
        set2 = set(p2)
        
        # 按类型分离
        result = set()
        for (s, e, t) in set1 | set2:
            if t in EMA_BETTER_TYPES:
                # EMA 优势类型: 优先 EMA, 同时也在 best 中则交集（提高精度）
                in_both = (s, e, t) in set1 and (s, e, t) in set2
                if in_both:
                    result.add((s, e, t))
                elif (s, e, t) in set2:
                    result.add((s, e, t))
            elif t in BEST_BETTER_TYPES:
                # Best 优势类型: 优先 best, 交集提高精度
                in_both = (s, e, t) in set1 and (s, e, t) in set2
                if in_both:
                    result.add((s, e, t))
                elif (s, e, t) in set1:
                    result.add((s, e, t))
            else:
                # 其他: 交集
                if (s, e, t) in set1 and (s, e, t) in set2:
                    result.add((s, e, t))
        
        ensemble.append(list(result))
    
    return ensemble


def main():
    parser = argparse.ArgumentParser(description="加权集成评估")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint1", type=str, default="outputs/best_model.pt")
    parser.add_argument("--checkpoint2", type=str, default="outputs/ema_model.pt")
    parser.add_argument("--no-knowledge", action="store_true")
    args = parser.parse_args()

    import yaml
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    from transformers import BertTokenizer
    from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge
    from src.model.crf import CRF
    from src.data.dataset import NERDataset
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

    local_path = config["model"].get("local_model_path", "data/models/bert-base-chinese")
    if os.path.exists(os.path.join(local_path, "vocab.txt")):
        tokenizer = BertTokenizer.from_pretrained(local_path, local_files_only=True)
    else:
        tokenizer = BertTokenizer.from_pretrained(
            config["model"]["encoder_name"],
            local_files_only=config["model"].get("local_files_only", True),
        )

    logger.info("Loading model 1: %s", args.checkpoint1)
    model1, dataset1, device = load_model_and_data(config, args.checkpoint1, knowledge_sources, tokenizer)
    logger.info("Loading model 2: %s", args.checkpoint2)
    model2, dataset2, _ = load_model_and_data(config, args.checkpoint2, knowledge_sources, tokenizer)

    logger.info("Evaluating model 1...")
    preds1, ems1, golds, texts, seq_lens1 = predict_with_emissions(model1, dataset1, device)
    logger.info("Evaluating model 2...")
    preds2, ems2, _, _, seq_lens2 = predict_with_emissions(model2, dataset2, device)

    # === 策略 1: Intersection (baseline) ===
    preds_intersect = []
    for p1, p2 in zip(preds1, preds2):
        preds_intersect.append(list(set(p1) & set(p2)))

    # === 策略 2: Union ===
    preds_union = []
    for p1, p2 in zip(preds1, preds2):
        preds_union.append(list(set(p1) | set(p2)))

    # === 策略 3: 加权集成 (per-type oracle) ===
    preds_weighted = weighted_entity_ensemble(preds1, preds2, NERDataset.ID2ENTITY)

    # === 策略 4: 软投票 (log-space averaged emissions + Viterbi) ===
    crf = model1.crf
    preds_soft = []
    for i, (e1, e2, sl) in enumerate(zip(ems1, ems2, seq_lens1)):
        soft_tags = soft_voting_decode(e1, e2, sl, crf, device)
        soft_tags_cpu = soft_tags[:sl].cpu().tolist()
        preds_soft.append(NERDataset.bio_to_entities(soft_tags_cpu, sl))

    # === 策略 5: 自适应集成 ===
    preds_adaptive = adaptive_ensemble(preds1, preds2, ems1, ems2, seq_lens1, NERDataset.ENTITY2ID)

    # 评估
    def evaluate(name, preds, golds):
        m = NERMetrics()
        for p, g in zip(preds, golds):
            m.update(p, g)
        return m.get_results()

    r_best = evaluate("best", preds1, golds)
    r_swa = evaluate("swa", preds2, golds)
    r_inter = evaluate("intersection", preds_intersect, golds)
    r_union = evaluate("union", preds_union, golds)
    r_weighted = evaluate("weighted", preds_weighted, golds)
    r_soft = evaluate("soft_voting", preds_soft, golds)
    r_adaptive = evaluate("adaptive", preds_adaptive, golds)

    print("\n" + "=" * 70)
    print("集成策略对比")
    print("=" * 70)
    print(f"{'Strategy':<20} {'Strict F1':>10} {'Precision':>10} {'Recall':>10}")
    print("-" * 50)
    for name, r in [("best_model.pt", r_best), ("ema_model.pt", r_swa),
                     ("Intersection", r_inter), ("Union", r_union),
                     ("加权集成 (Oracle)", r_weighted), ("软投票 (Soft)", r_soft),
                     ("自适应 (Adaptive)", r_adaptive)]:
        print(f"{name:<20} {r['strict']['f1']:>10.4f} {r['strict']['precision']:>10.4f} {r['strict']['recall']:>10.4f}")

    best_strategy = max(
        [("Intersection", r_inter), ("Union", r_union),
         ("加权集成", r_weighted), ("软投票", r_soft),
         ("自适应", r_adaptive)],
        key=lambda x: x[1]["strict"]["f1"]
    )
    print(f"\n最佳集成策略: {best_strategy[0]} (F1={best_strategy[1]['strict']['f1']:.4f})")

    # Per-type 对比（加权集成 vs best vs swa）
    print("\n" + "=" * 70)
    print("Per-type F1: 加权集成 vs best vs swa")
    print("=" * 70)
    for etype in sorted(r_weighted["per_type"].keys()):
        w_f1 = r_weighted["per_type"][etype]["f1"]
        b_f1 = r_best["per_type"][etype]["f1"]
        s_f1 = r_swa["per_type"][etype]["f1"]
        best_other = max(b_f1, s_f1)
        diff = w_f1 - best_other
        marker = "▲" if diff > 0.005 else ("▼" if diff < -0.005 else "—")
        print(f"  {etype:15s}: weighted={w_f1:.4f}  best={b_f1:.4f}  swa={s_f1:.4f}  {marker} {diff:+.4f}")

    # 保存集成模型 (Intersection + Soft Voting)
    from src.ensemble_model import EnsembleModel
    for strategy, fname in [("intersection", "ensemble_intersect.pt"),
                             ("soft_voting", "ensemble_soft_voting.pt")]:
        output_path = os.path.join("outputs", fname)
        logger.info("Saving ensemble model: %s", output_path)
        ensemble = EnsembleModel(
            args.checkpoint1, args.checkpoint2, config,
            strategy=strategy,
            knowledge_sources=knowledge_sources, tokenizer=tokenizer,
        )
        ensemble.save(output_path)

    # 保存
    result = {
        "best": r_best["strict"],
        "swa": r_swa["strict"],
        "intersection": r_inter["strict"],
        "union": r_union["strict"],
        "weighted": r_weighted["strict"],
        "soft_voting": r_soft["strict"],
        "per_type_weighted": r_weighted["per_type"],
    }
    print("\n" + json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
