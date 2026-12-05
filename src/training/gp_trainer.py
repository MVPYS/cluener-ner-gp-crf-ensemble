# -*- coding: utf-8 -*-
"""GlobalPointer 训练器（含训练配方栈）

基础: AdamW 分组学习率 + 线性 warmup/decay + 梯度累积 + 梯度裁剪
      + 可选 fp16 + dev F1 早停 + best checkpoint

配方栈（均可通过 training.* 开关，默认关闭，保持向后兼容）:
  - fgm_epsilon / fgm_start_epoch : FGM 对抗训练（词嵌入扰动）
  - rdrop_weight                  : R-Drop 双向 KL 一致性（GP logits 上的 Bernoulli KL）
  - ms_dropout_k                  : multi-sample dropout（k 次前向平均 loss）
  - ema_decay / ema_start_f1      : 参数 EMA（评估与保存用 EMA 权重）
  - llrd_decay                    : 编码器分层学习率衰减
"""
import copy
import logging
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ 辅助组件
class FGM:
    """Fast Gradient Method：按梯度方向扰动词嵌入"""

    def __init__(self, model, epsilon):
        self.model = model
        self.epsilon = float(epsilon)
        self.backup = {}

    def attack(self):
        for name, param in self.model.named_parameters():
            if "word_embeddings" not in name or param.grad is None:
                continue
            self.backup[name] = param.data.clone()
            norm = param.grad.norm()
            if norm > 1e-8:
                param.data.add_(self.epsilon * param.grad / norm)

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


class EMA:
    """参数指数移动平均"""

    def __init__(self, model, decay):
        self.decay = float(decay)
        self.shadow = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}
        self.backup = {}
        self.active = False

    def update(self, model):
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)

    def apply(self, model):
        self.backup = {n: p.data.clone() for n, p in model.named_parameters() if n in self.shadow}
        for n, p in model.named_parameters():
            if n in self.shadow:
                p.data.copy_(self.shadow[n])

    def restore(self, model):
        for n, p in model.named_parameters():
            if n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup = {}


def bernoulli_kl(logits_a, logits_b, mask=None):
    """两个 Bernoulli 分布（sigmoid(logits)）的双向 KL 平均"""
    pa = torch.sigmoid(logits_a.float())
    pb = torch.sigmoid(logits_b.float())
    eps = 1e-6
    pa = pa.clamp(eps, 1 - eps)
    pb = pb.clamp(eps, 1 - eps)
    kl = pa * (pa.log() - pb.log()) + (1 - pa) * ((1 - pa).log() - (1 - pb).log())
    if mask is not None:
        kl = kl * mask.float()
        return kl.sum() / mask.float().sum().clamp_min(1.0)
    return kl.mean()


class GPTrainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.tc = config.get("training", {})
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # 配方开关
        self.fgm_eps = float(self.tc.get("fgm_epsilon", 0.0))
        self.fgm_start_epoch = int(self.tc.get("fgm_start_epoch", 2))
        self.rdrop_w = float(self.tc.get("rdrop_weight", 0.0))
        self.ms_k = int(self.tc.get("ms_dropout_k", 0))
        self.ema_decay = float(self.tc.get("ema_decay", 0.0))
        self.ema_start_f1 = float(self.tc.get("ema_start_f1", 0.5))
        self.llrd_decay = float(self.tc.get("llrd_decay", 1.0))
        self.hard_neg_w = float(self.tc.get("hard_neg_weight", 0.0))
        self.hard_negs = {}
        hn_path = self.tc.get("hard_negatives_path", "")
        if self.hard_neg_w > 0 and hn_path:
            import json as _json
            full = hn_path if os.path.isabs(hn_path) else os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), hn_path)
            self.hard_negs = {int(k): v for k, v in _json.load(open(full, encoding="utf-8"))["negatives"].items()}
            logger.info("硬负例已加载: %d 条样本, 权重=%.3f", len(self.hard_negs), self.hard_neg_w)
        self.fgm = FGM(self.model, self.fgm_eps) if self.fgm_eps > 0 else None
        self.ema = EMA(self.model, self.ema_decay) if self.ema_decay > 0 else None

        self.optimizer = self._create_optimizer()
        self.scheduler = None
        self.fp16 = bool(self.tc.get("fp16", False))
        self.scaler = torch.amp.GradScaler("cuda") if (self.fp16 and torch.cuda.is_available()) else None

        self.global_step = 0
        self.best_f1 = 0.0
        self._patience_counter = 0
        self._ema_active = False
        self._eval_mode = "raw"

        output_dir = self.tc.get("output_dir", "outputs")
        log_dir = self.tc.get("log_dir", "logs")
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        logger.info("配方栈: fgm=%s(eps=%.2f,start_epoch=%d) rdrop=%.2f ms_k=%d ema=%.4f llrd=%.3f",
                    self.fgm is not None, self.fgm_eps, self.fgm_start_epoch,
                    self.rdrop_w, self.ms_k, self.ema_decay, self.llrd_decay)

    # -------------------------------------------------------------- optimizer
    def _encoder_layers(self):
        enc = self.model.encoder
        inner = getattr(enc, "model", None) or getattr(enc, "encoder", None)
        if inner is not None and hasattr(inner, "layer"):
            return inner.layer
        return None

    def _create_optimizer(self):
        no_decay = ["bias", "LayerNorm.weight"]
        encoder_lr = self.tc.get("encoder_lr", 2e-5)
        other_lr = self.tc.get("other_lr", 5e-5)
        weight_decay = self.tc.get("weight_decay", 0.01)

        def split_params(params):
            wd, nowd = [], []
            for n, p in params:
                if not p.requires_grad:
                    continue
                (nowd if any(nd in n for nd in no_decay) else wd).append(p)
            return wd, nowd

        groups = []
        layers = self._encoder_layers() if self.llrd_decay < 1.0 else None
        if layers is not None:
            n_layers = len(layers)
            base_lr = encoder_lr * (self.llrd_decay ** n_layers)
            # 词嵌入层（最底层 lr 最低）
            emb_params = [(n, p) for n, p in self.model.encoder.named_parameters()
                          if n.startswith("embeddings.") or ".embeddings." in n]
            wd, nowd = split_params(emb_params)
            if wd:
                groups.append({"params": wd, "lr": base_lr, "weight_decay": weight_decay})
            if nowd:
                groups.append({"params": nowd, "lr": base_lr, "weight_decay": 0.0})
            for i, layer in enumerate(layers):
                lr_i = encoder_lr * (self.llrd_decay ** (n_layers - i - 1))
                wd, nowd = split_params(list(layer.named_parameters()))
                if wd:
                    groups.append({"params": wd, "lr": lr_i, "weight_decay": weight_decay})
                if nowd:
                    groups.append({"params": nowd, "lr": lr_i, "weight_decay": 0.0})
            logger.info("LLRD: %d 层, decay=%.3f, 底层 lr=%.2e, 顶层 lr=%.2e",
                        n_layers, self.llrd_decay, base_lr, encoder_lr)
            # pooler / 其余编码器参数
            covered = {id(p) for g in groups for p in g["params"]}
            rest_enc = [(n, p) for n, p in self.model.encoder.named_parameters()
                        if p.requires_grad and id(p) not in covered]
            wd, nowd = split_params(rest_enc)
            if wd:
                groups.append({"params": wd, "lr": encoder_lr, "weight_decay": weight_decay})
            if nowd:
                groups.append({"params": nowd, "lr": encoder_lr, "weight_decay": 0.0})
        else:
            wd, nowd = split_params(list(self.model.encoder.named_parameters()))
            if wd:
                groups.append({"params": wd, "lr": encoder_lr, "weight_decay": weight_decay})
            if nowd:
                groups.append({"params": nowd, "lr": encoder_lr, "weight_decay": 0.0})

        wd, nowd = split_params(list(self.model.dense.named_parameters()))
        if wd:
            groups.append({"params": wd, "lr": other_lr, "weight_decay": weight_decay})
        if nowd:
            groups.append({"params": nowd, "lr": other_lr, "weight_decay": 0.0})

        knowledge_lr = self.tc.get("knowledge_lr", 1e-3)
        knowledge_params = [p for n, p in self.model.named_parameters()
                            if p.requires_grad and n.startswith("k_")]
        if knowledge_params:
            groups.append({"params": knowledge_params, "lr": knowledge_lr, "weight_decay": 0.0})
            logger.info("知识增强参数组: %d 个参数, lr=%.1e", len(knowledge_params), knowledge_lr)

        covered = {id(p) for g in groups for p in g["params"]}
        rest = [p for p in self.model.parameters() if p.requires_grad and id(p) not in covered]
        if rest:
            groups.append({"params": rest, "lr": other_lr, "weight_decay": 0.0})
        return torch.optim.AdamW(groups, lr=encoder_lr)

    def _create_scheduler(self, total_steps):
        warmup_steps = max(1, int(total_steps * self.tc.get("warmup_ratio", 0.1)))
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
        logger.info("Scheduler: linear warmup=%d / total=%d", warmup_steps, total_steps)

    # -------------------------------------------------------------- checkpoint
    def _save_checkpoint(self, path, step, is_best=False):
        use_ema = bool(is_best and self.ema is not None and self._ema_active
                       and getattr(self, "_eval_mode", "raw") == "ema")
        if use_ema:
            self.ema.apply(self.model)
            state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.ema.restore(self.model)
        else:
            state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        torch.save(
            {
                "model_state_dict": state,
                "config": self.config,
                "best_f1": self.best_f1,
                "step": step,
                "ema": use_ema,
            },
            path,
        )
        logger.info("模型已保存: %s%s", path, " (EMA)" if use_ema else "")

    def _evaluate(self, eval_dataset, threshold):
        """同时评估 raw 与 EMA（若已激活），取较优者；结果写入 self._eval_mode"""
        from src.training.gp_evaluator import evaluate_gp
        raw = evaluate_gp(self.model, eval_dataset, self.config, threshold=threshold)
        raw_f1 = raw.get("strict", {}).get("f1", 0.0)
        best_f1, mode = raw_f1, "raw"
        if self.ema is not None and self._ema_active:
            self.ema.apply(self.model)
            ema = evaluate_gp(self.model, eval_dataset, self.config, threshold=threshold)
            ema_f1 = ema.get("strict", {}).get("f1", 0.0)
            self.ema.restore(self.model)
            if ema_f1 > raw_f1:
                best_f1, mode = ema_f1, "ema"
        self._eval_mode = mode
        self.model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return best_f1

    # -------------------------------------------------------------- train step
    def _forward(self, kwargs):
        outputs = self.model(**kwargs)
        return outputs

    def _loss_with_recipe(self, kwargs, epoch, attention_mask, batch_idx=None):
        tc_losses = []
        outputs = self._forward(kwargs)
        loss = outputs["loss"]
        tc_losses.append(loss)

        scores = outputs.get("scores")

        # multi-sample dropout：多次前向平均 loss
        if self.ms_k > 1:
            for _ in range(self.ms_k - 1):
                out_k = self._forward(kwargs)
                tc_losses.append(out_k["loss"])

        # R-Drop：第二次前向 + 双向 KL
        if self.rdrop_w > 0 and scores is not None:
            out2 = self._forward(kwargs) if self.ms_k <= 1 else self._forward(kwargs)
            s1, s2 = scores, out2.get("scores")
            if s2 is not None:
                valid = self.model._build_valid_pairs(attention_mask)
                kl = bernoulli_kl(s1, s2, valid.expand_as(s1))
                tc_losses.append(self.rdrop_w * kl)

        total = sum(tc_losses) / len(tc_losses) if self.ms_k > 1 else tc_losses[0] + sum(tc_losses[1:])

        # FGM 对抗训练
        if self.fgm is not None and epoch >= self.fgm_start_epoch:
            self.fgm.attack()
            out_adv = self._forward(kwargs)
            self.fgm.restore()
            total = 0.5 * (total + out_adv["loss"])
            if self.rdrop_w > 0 and scores is not None and out_adv.get("scores") is not None:
                valid = self.model._build_valid_pairs(attention_mask)
                total = total + 0.5 * self.rdrop_w * bernoulli_kl(scores, out_adv["scores"],
                                                                  valid.expand_as(scores))
        # 硬负例辅助 BCE：对该类"高共识但 gold 缺失"的 span 显式压低
        if self.hard_neg_w > 0 and self.hard_negs and batch_idx is not None and scores is not None:
            import torch.nn.functional as _F
            bc = 0
            n_neg = 0
            for b, sidx in enumerate(batch_idx):
                for (s0, e0, tname) in self.hard_negs.get(int(sidx), []):
                    from src.data.dataset import NERDataset as _ND
                    _tid = _ND.ENTITY2ID.get(tname)
                    if _tid is None:
                        continue
                    c = int(_tid) - 1
                    i, j = int(s0) + 1, int(e0) + 1
                    if i >= scores.size(2) or j >= scores.size(3):
                        continue
                    logit = scores[b, c, i, j]
                    bc = bc + _F.binary_cross_entropy_with_logits(
                        logit.unsqueeze(0), torch.zeros(1, device=logit.device, dtype=logit.dtype))
                    n_neg += 1
            if n_neg:
                total = total + self.hard_neg_w * (bc / n_neg)
        return total, tc_losses

    def train(self, train_dataset, eval_dataset=None, threshold=0.0):
        tc = self.tc
        train_batch_size = tc.get("train_batch_size", 4)
        accumulation = tc.get("gradient_accumulation_steps", 8)
        loader = DataLoader(
            train_dataset, batch_size=train_batch_size, shuffle=True,
            collate_fn=train_dataset.collate_fn, num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False,
        )
        steps_per_epoch = len(loader)
        updates_per_epoch = math.ceil(steps_per_epoch / accumulation)
        num_epochs = tc.get("num_epochs", 10)
        total_steps = updates_per_epoch * num_epochs
        self._create_scheduler(total_steps)

        eval_steps = tc.get("eval_steps", 100)
        patience = tc.get("early_stopping_patience", 8)
        max_grad_norm = tc.get("max_grad_norm", 1.0)
        logging_steps = tc.get("logging_steps", 10)
        output_dir = tc.get("output_dir", "outputs")

        logger.info(
            "开始训练: epochs=%d, steps/epoch=%d, updates/epoch=%d, total=%d | FP16=%s | 累积=%d",
            num_epochs, steps_per_epoch, updates_per_epoch, total_steps, self.fp16, accumulation,
        )

        should_stop = False
        for epoch in range(num_epochs):
            self.model.train()
            pbar = tqdm(loader, desc=f"Epoch {epoch + 1}")
            for step, batch in enumerate(pbar):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                kwargs = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}
                if "knowledge_vecs" in batch:
                    kv = batch["knowledge_vecs"]
                    kwargs["knowledge_vecs"] = ({k: v.to(self.device) for k, v in kv.items()}
                                                if isinstance(kv, dict) else kv.to(self.device))

                if self.scaler:
                    with torch.amp.autocast("cuda"):
                        total, _ = self._loss_with_recipe(kwargs, epoch, attention_mask,
                                                          batch.get("idx"))
                        loss = total / accumulation
                    self.scaler.scale(loss).backward()
                else:
                    total, _ = self._loss_with_recipe(kwargs, epoch, attention_mask,
                                                      batch.get("idx"))
                    (total / accumulation).backward()

                if (step + 1) % accumulation == 0 or (step + 1) == len(loader):
                    if self.scaler:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                        self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                    if self.ema is not None and self.best_f1 >= self.ema_start_f1:
                        if not self._ema_active:
                            # 关键：以当前（已训练）权重初始化 EMA 影子参数，
                            # 否则 0.999 衰减下影子长期停留在随机初始化附近
                            self._ema_active = True
                            self.ema = EMA(self.model, self.ema_decay)
                            logger.info("EMA 激活（以当前权重初始化），decay=%.4f", self.ema_decay)
                        else:
                            self.ema.update(self.model)

                    current_lr = self.scheduler.get_last_lr()[0]
                    pbar.set_postfix({"loss": f"{total.item():.4f}", "lr": f"{current_lr:.2e}"})

                    if self.global_step % logging_steps == 0:
                        logger.info("Step %d: Loss=%.4f LR=%.2e%s", self.global_step, total.item(),
                                    current_lr, " [EMA]" if self._ema_active else "")

                    if eval_dataset is not None and self.global_step % eval_steps == 0:
                        f1 = self._evaluate(eval_dataset, threshold)
                        if f1 > self.best_f1:
                            self.best_f1 = f1
                            self._patience_counter = 0
                            self._save_checkpoint(os.path.join(output_dir, "best_model.pt"),
                                                  self.global_step, is_best=True)
                            logger.info("评估 F1 (严格): %.4f (新纪录)", f1)
                        else:
                            if patience > 0:
                                self._patience_counter += 1
                                logger.info("评估 F1 (严格): %.4f, 最佳: %.4f (patience=%d/%d)",
                                            f1, self.best_f1, self._patience_counter, patience)
                                if self._patience_counter >= patience:
                                    should_stop = True
                                    logger.info("Early stopping triggered! 最佳 F1: %.4f", self.best_f1)
                                    break
                            else:
                                logger.info("评估 F1 (严格): %.4f, 最佳: %.4f", f1, self.best_f1)
            if should_stop:
                break

        logger.info("训练完成! 最佳 F1: %.4f", self.best_f1)
        return self.best_f1
