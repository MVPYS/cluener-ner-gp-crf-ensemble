#!/usr/bin/env python
"""Address 实体专用微调（Curriculум Learning 补弱策略）
加载 best_model.pt，用 address-only 子集 + 高 LR 微调 2-3 epoch，
聚焦 address F1 提升。

用法: python scripts/finetune_address.py --checkpoint outputs/best_model.pt --epochs 3
"""
import os, sys, json, argparse, logging
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

import yaml, torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from copy import deepcopy


class AddressSubset(Dataset):
    """从训练集中筛选包含 address 实体的样本 + 保留少量其他类型样本防止遗忘"""
    
    def __init__(self, data_path, tokenizer, max_seq_length, knowledge=None, knowledge_sources=None,
                 address_ratio=0.7, keep_all=False):
        from src.data.dataset import NERDataset
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        
        with open(data_path, "r", encoding="utf-8") as f:
            all_samples = json.load(f)
        
        address_samples = []
        other_samples = []
        for s in all_samples:
            has_address = any(e[2] == "address" for e in s.get("entities", []))
            # 也纳入包含 scene 的样本（scene 和 address 有边界重叠特征）
            has_scene = any(e[2] == "scene" for e in s.get("entities", []))
            if has_address or has_scene:
                address_samples.append(s)
            else:
                other_samples.append(s)
        
        # 地址类样本全部保留 + 采样非地址样本防止灾难性遗忘
        import random
        random.seed(42)
        n_other = int(len(address_samples) * (1 - address_ratio) / address_ratio) if not keep_all else len(other_samples)
        n_other = min(n_other, len(other_samples))
        selected_other = random.sample(other_samples, n_other) if n_other > 0 else []
        
        self.samples = address_samples + selected_other
        logger.info("Address 微调子集: %d address/scene + %d other = %d total",
                     len(address_samples), len(selected_other), len(self.samples))
        
        # 使用 NERDataset 的内部逻辑
        self._knowledge = knowledge
        self._knowledge_sources = knowledge_sources
        
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        text = sample["text"]
        entities = sample.get("entities", [])
        
        encoding = self.tokenizer(
            text, max_length=self.max_seq_length, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        
        from src.data.dataset import NERDataset
        labels = torch.zeros(self.max_seq_length, dtype=torch.long)
        for ent in entities:
            start, end, etype = ent
            eid = NERDataset.ENTITY2ID.get(etype, 0)
            if eid == 0:
                continue
            tok_start = start + 1
            tok_end = end + 1
            if tok_end >= self.max_seq_length:
                continue
            labels[tok_start] = 2 * eid - 1
            for pos in range(tok_start + 1, tok_end + 1):
                labels[pos] = 2 * eid
        
        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "text": text,
        }
        
        if self._knowledge_sources:
            k_vecs = {}
            if "word_vector" in self._knowledge_sources and self._knowledge_sources["word_vector"].is_built():
                wv = self._knowledge_sources["word_vector"]
                k_vecs["word_vector"] = torch.tensor(
                    wv.get_knowledge_vectors(text, self.max_seq_length), dtype=torch.float
                )
            if "hownet" in self._knowledge_sources and self._knowledge_sources["hownet"].is_built():
                hn = self._knowledge_sources["hownet"]
                k_vecs["hownet"] = torch.tensor(
                    hn.get_knowledge_vectors(text, self.max_seq_length), dtype=torch.float
                )
            if "gazetteer" in self._knowledge_sources and self._knowledge_sources["gazetteer"].is_built():
                gz = self._knowledge_sources["gazetteer"]
                k_vecs["gazetteer"] = torch.tensor(
                    gz.get_knowledge_vectors(text, self.max_seq_length), dtype=torch.float
                )
            result["knowledge_vecs"] = k_vecs
        elif self._knowledge is not None and self._knowledge.is_built():
            k_vecs = self._knowledge.get_knowledge_vectors(text, self.max_seq_length)
            result["knowledge_vecs"] = torch.tensor(k_vecs, dtype=torch.float)
        
        return result
    
    @staticmethod
    def collate_fn(batch):
        input_ids = torch.stack([b["input_ids"] for b in batch])
        attention_mask = torch.stack([b["attention_mask"] for b in batch])
        labels = torch.stack([b["labels"] for b in batch])
        texts = [b["text"] for b in batch]
        result = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels, "texts": texts}
        if "knowledge_vecs" in batch[0]:
            kv = batch[0]["knowledge_vecs"]
            if isinstance(kv, dict):
                result["knowledge_vecs"] = {
                    k: torch.stack([b["knowledge_vecs"][k] for b in batch]) for k in kv
                }
            else:
                result["knowledge_vecs"] = torch.stack([b["knowledge_vecs"] for b in batch])
        return result


def main():
    parser = argparse.ArgumentParser(description="Address 专用微调")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4, help="微调学习率 (默认1e-4, 比正常3e-5高)")
    parser.add_argument("--address-weight", type=float, default=10.0, help="Address 类型在辅助 loss 中的权重")
    parser.add_argument("--aux-loss-weight", type=float, default=0.3, help="辅助 loss 总权重")
    parser.add_argument("--freeze-layers", type=int, default=6, help="冻结 BERT 前 N 层")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=str, default="outputs/address_finetuned.pt")
    args = parser.parse_args()
    
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    from transformers import BertTokenizer
    from src.model.ner_model import NERModel
    from src.knowledge import WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge
    from src.training.evaluator import Evaluator

    # 构建知识词表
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
    
    # 加载模型
    wv = knowledge_sources.get("word_vector")
    model = NERModel(config, knowledge=wv)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    logger.info("Checkpoint 已加载: %s (best_f1=%.4f)", args.checkpoint, ckpt.get("best_f1", 0))
    
    # 临时提高 address 权重
    original_weights = dict(NERModel._TYPE_WEIGHTS)
    NERModel._TYPE_WEIGHTS[1] = args.address_weight   # address: 5.0 → 10.0
    NERModel._TYPE_WEIGHTS[10] = max(NERModel._TYPE_WEIGHTS.get(10, 2.0), args.address_weight * 0.5)  # scene 也提高
    
    # 临时提高 aux_loss_weight
    original_aux = config["model"].get("aux_loss_weight", 0.05)
    config["model"]["aux_loss_weight"] = args.aux_loss_weight
    
    # 冻结 BERT 底层
    if args.freeze_layers > 0:
        logger.info("冻结 BERT 前 %d 层", args.freeze_layers)
        all_layers = list(model.encoder.bert.encoder.layer)
        for layer in all_layers[:args.freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # 构建 address 子集
    train_path = os.path.join(config["data"]["processed_dir"], "train.json")
    train_dataset = AddressSubset(
        train_path, tokenizer,
        max_seq_length=config["training"]["max_seq_length"],
        knowledge_sources=knowledge_sources,
        address_ratio=0.7,
    )
    
    # 构建验证集
    from src.data.dataset import NERDataset
    dev_path = os.path.join(config["data"]["processed_dir"], "dev.json")
    dev_dataset = NERDataset(
        data_path=dev_path, tokenizer=tokenizer,
        max_seq_length=config["training"]["max_seq_length"],
        knowledge=wv, knowledge_sources=knowledge_sources,
    )
    
    logger.info("Address 微调集: %d samples, 验证集: %d samples", len(train_dataset), len(dev_dataset))
    
    # 评估微调前
    logger.info("=== 微调前评估 ===")
    evaluator = Evaluator(model, config)
    results_before = evaluator.evaluate(dev_dataset)
    
    # 创建 optimizer（分层学习率）
    no_decay = ["bias", "LayerNorm.weight"]
    encoder_params = []
    other_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "encoder" in n:
            encoder_params.append(p)
        else:
            other_params.append(p)
    
    optimizer = torch.optim.AdamW([
        {"params": encoder_params, "lr": args.lr * 0.3, "weight_decay": 0.01},   # encoder 低 LR
        {"params": other_params, "lr": args.lr, "weight_decay": 0.01},             # CRF/知识层 高 LR
    ])
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=train_dataset.collate_fn, num_workers=0,
    )
    
    # 微调循环
    scaler = torch.amp.GradScaler("cuda") if torch.cuda.is_available() else None
    best_address_f1 = 0.0
    
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for step, batch in enumerate(train_loader):
            kwargs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "labels": batch["labels"].to(device),
                "use_knowledge": "knowledge_vecs" in batch,
            }
            if "knowledge_vecs" in batch:
                kv = batch["knowledge_vecs"]
                if isinstance(kv, dict):
                    kwargs["knowledge_vecs"] = {k: v.to(device) for k, v in kv.items()}
                else:
                    kwargs["knowledge_vecs"] = kv.to(device)
            
            optimizer.zero_grad()
            
            if scaler:
                with torch.amp.autocast("cuda"):
                    outputs = model(**kwargs)
                    loss = outputs["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(**kwargs)
                loss = outputs["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / max(len(train_loader), 1)
        logger.info("Epoch %d/%d, Loss=%.4f", epoch + 1, args.epochs, avg_loss)
        
        # 每个 epoch 评估
        model.eval()
        results = evaluator.evaluate(dev_dataset)
        addr_f1 = results["per_type"].get("address", {}).get("f1", 0)
        logger.info("  Strict F1: %.4f, Address F1: %.4f", results["strict"]["f1"], addr_f1)
        model.train()
    
    # 恢复配置
    NERModel._TYPE_WEIGHTS = original_weights
    config["model"]["aux_loss_weight"] = original_aux
    
    # 最终评估
    model.eval()
    logger.info("=== 微调后评估 ===")
    results_after = evaluator.evaluate(dev_dataset)
    
    # 保存
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
        "address_f1_before": results_before["per_type"].get("address", {}).get("f1", 0),
        "address_f1_after": results_after["per_type"].get("address", {}).get("f1", 0),
    }, args.output)
    logger.info("模型已保存: %s", args.output)
    
    # 报告
    print("\n" + "=" * 60)
    print("Address 微调结果")
    print("=" * 60)
    print(f"微调前: Strict F1={results_before['strict']['f1']:.4f}, "
          f"Address F1={results_before['per_type'].get('address', {}).get('f1', 0):.4f}")
    print(f"微调后: Strict F1={results_after['strict']['f1']:.4f}, "
          f"Address F1={results_after['per_type'].get('address', {}).get('f1', 0):.4f}")
    addr_diff = results_after['per_type'].get('address', {}).get('f1', 0) - results_before['per_type'].get('address', {}).get('f1', 0)
    print(f"Address F1 Δ: {addr_diff:+.4f}")
    scene_diff = results_after['per_type'].get('scene', {}).get('f1', 0) - results_before['per_type'].get('scene', {}).get('f1', 0)
    print(f"Scene F1 Δ:   {scene_diff:+.4f}")


if __name__ == "__main__":
    main()
