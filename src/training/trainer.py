"""训练器
支持 FP16 混合精度训练、梯度累积、学习率 Warmup
RTX 4060 8GB 优化
"""
import os
import math
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm

from src.utils.memory import print_gpu_memory

logger = logging.getLogger(__name__)




class EMA:
    """指数移动平均: 维护参数的平滑副本，eval时使用EMA参数"""
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self._registered = False

    def _register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()
        self._registered = True

    def update(self):
        if not self._registered:
            self._register()
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    if name not in self.shadow:
                        # 新出现的参数（如预热后解冻的 BERT）
                        self.shadow[name] = param.data.clone().detach()
                    else:
                        self.shadow[name] = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data

    def reset(self):
        """重置为当前模型权重，用于 best 之后只平滑短窗口。"""
        self.shadow = {
            name: param.data.clone().detach()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        self._registered = True

    def apply_shadow(self):
        if not self._registered:
            self._register()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()

class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.tc = config.get("training", {})

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.optimizer = self._create_optimizer()
        self.scheduler = None
        self.scaler = torch.amp.GradScaler("cuda") if self.tc.get("fp16", False) and torch.cuda.is_available() else None

        self.global_step = 0
        self.warmup_steps = 0
        self.best_f1 = 0.0
        self._patience_counter = 0
        self._saved_scheduler_state = None
        self.ema = EMA(model, decay=self.tc.get('ema_decay', 0.999)) if self.tc.get('ema_decay', 0) > 0 else None

        # SWA: 对最后几个 epoch 的权重做平均
        swa_start_epoch = self.tc.get("swa_start_epoch", 0)
        self.swa_enabled = swa_start_epoch > 0
        self.swa_start_epoch = swa_start_epoch
        self.swa_state_dict = None
        self.swa_count = 0

        os.makedirs(self.tc.get("output_dir", "outputs"), exist_ok=True)
        os.makedirs(self.tc.get("log_dir", "logs"), exist_ok=True)
        self.avg_checkpoint_count = max(0, self.tc.get("avg_checkpoint_count", 5))
        self.ema_start_f1 = self.tc.get("ema_start_f1", 0.5)
        self._ema_reset_pending = False
        avg_dir = self.tc.get("avg_checkpoint_dir", "avg_checkpoints")
        if not os.path.isabs(avg_dir):
            avg_dir = os.path.join(self.tc.get("output_dir", "outputs"), avg_dir)
        self.avg_checkpoint_dir = avg_dir
        os.makedirs(self.avg_checkpoint_dir, exist_ok=True)
        self._avg_candidates = []
        self._last_avg_checkpoint_step = -self.tc.get("avg_checkpoint_interval", 1000)
        self._main_training_started = False

    def _create_optimizer(self):
        no_decay = ["bias", "LayerNorm.weight"]
        encoder_lr = self.tc.get("encoder_lr", 2e-5)
        other_lr = self.tc.get("other_lr", 1e-3)
        weight_decay = self.tc.get("weight_decay", 0.01)

        optimizer_grouped_parameters = []

        # ===== LLRD: Layer-wise Learning Rate Decay =====
        # 底层 lr=0.65×base, 中层 lr=0.85×base, 顶层 lr=base
        num_layers = 12  # RoBERTa-base/bert-base 均为12层
        # 可配置: llrd_decay=1.0 表示关闭分层学习率（所有层同一 lr）
        layer_lr_decay = self.tc.get("llrd_decay", 0.90)  # 每层衰减系数

        encoder = self.model.encoder.backbone
        if hasattr(encoder, 'encoder') and hasattr(encoder.encoder, 'layer'):
            layers = encoder.encoder.layer
            num_layers = len(layers)

            for i, layer in enumerate(layers):
                depth_ratio = i / max(num_layers - 1, 1)
                layer_lr = encoder_lr * (layer_lr_decay ** (num_layers - 1 - i))

                layer_params_wd = [p for n, p in layer.named_parameters()
                                   if p.requires_grad and not any(nd in n for nd in no_decay)]
                layer_params_nowd = [p for n, p in layer.named_parameters()
                                     if p.requires_grad and any(nd in n for nd in no_decay)]

                if layer_params_wd:
                    optimizer_grouped_parameters.append({
                        "params": layer_params_wd, "lr": layer_lr,
                        "weight_decay": weight_decay,
                    })
                if layer_params_nowd:
                    optimizer_grouped_parameters.append({
                        "params": layer_params_nowd, "lr": layer_lr,
                        "weight_decay": 0.0,
                    })

            # Embedding 层 (最底层, 最小LR)
            emb_params_wd = [p for n, p in encoder.embeddings.named_parameters()
                             if p.requires_grad and not any(nd in n for nd in no_decay)]
            emb_params_nowd = [p for n, p in encoder.embeddings.named_parameters()
                               if p.requires_grad and any(nd in n for nd in no_decay)]
            emb_lr = encoder_lr * (layer_lr_decay ** num_layers)
            if emb_params_wd:
                optimizer_grouped_parameters.append({
                    "params": emb_params_wd, "lr": emb_lr, "weight_decay": weight_decay,
                })
            if emb_params_nowd:
                optimizer_grouped_parameters.append({
                    "params": emb_params_nowd, "lr": emb_lr, "weight_decay": 0.0,
                })
        else:
            # 回退: 统一 encoder lr
            optimizer_grouped_parameters.append({
                "params": [p for n, p in self.model.encoder.named_parameters()
                           if not any(nd in n for nd in no_decay)],
                "lr": encoder_lr, "weight_decay": weight_decay,
            })
            optimizer_grouped_parameters.append({
                "params": [p for n, p in self.model.encoder.named_parameters()
                           if any(nd in n for nd in no_decay)],
                "lr": encoder_lr, "weight_decay": 0.0,
            })

        knowledge_lr = self.tc.get("knowledge_lr", 1e-3)

        knowledge_params = []
        crf_params = []
        other_params = []

        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("encoder."):
                continue  # 已在上面两组中处理
            if any(n.startswith(p) for p in ("word_knowledge_encoder.", "hownet_knowledge_encoder.",
                    "word_knowledge_to_hidden.", "hownet_knowledge_to_hidden.",
                    "knowledge_encoder.", "knowledge_to_hidden.",
                    "gazetteer_word_encoder.", "gazetteer_word_to_hidden.",
                    "gazetteer_embedding.", "gazetteer_to_word.",
                    "geonames_encoder.", "geonames_to_word.",
                    "openconcepts_encoder.", "openconcepts_to_word.")) or \
               n in ("word_gate", "hownet_gate", "gazetteer_word_gate", "fusion_weight_word", "fusion_weight_hownet") or \
               n.startswith(("gate_predictor.", "stream_fusion.", "scene_boundary_head.")):
                knowledge_params.append(p)
            elif n.startswith("crf."):
                crf_params.append(p)
            else:
                other_params.append(p)

        if knowledge_params:
            optimizer_grouped_parameters.append({
                "params": knowledge_params, "lr": knowledge_lr, "weight_decay": 0.0,
            })
        if crf_params:
            optimizer_grouped_parameters.append({
                "params": crf_params, "lr": other_lr, "weight_decay": weight_decay,
            })
        if other_params:
            optimizer_grouped_parameters.append({
                "params": other_params, "lr": other_lr, "weight_decay": weight_decay,
            })

        return torch.optim.AdamW(optimizer_grouped_parameters, lr=encoder_lr)

    def _create_scheduler(self, total_steps):
        use_cosine = self.tc.get("cosine_schedule", True)
        if use_cosine:
            t0 = self.tc.get("cos_restart_steps", 3345)
            t_mult = self.tc.get("cos_restart_mult", 2)
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=t0,
                T_mult=t_mult,
                eta_min=self.tc.get("cos_eta_min", 1e-6),
            )
            logger.info("Scheduler: CosineAnnealingWarmRestarts (T_0=%d, T_mult=%d, eta_min=%.1e)",
                        t0, t_mult, self.tc.get("cos_eta_min", 1e-6))
        else:
            warmup_steps = max(1, int(total_steps * self.tc.get("warmup_ratio", 0.1)))
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )

    def _get_effective_accumulation(self, loader_len):
        accumulation = self.tc.get("gradient_accumulation_steps", 2)
        if loader_len < accumulation:
            logger.info("梯度累积步数: %d -> %d (loader 样本太少)", accumulation, loader_len)
            accumulation = max(1, loader_len)
        return accumulation

    def _build_model_kwargs(self, batch):
        kwargs = {
            "input_ids": batch["input_ids"].to(self.device),
            "attention_mask": batch["attention_mask"].to(self.device),
            "labels": batch["labels"].to(self.device),
            "use_knowledge": "knowledge_vecs" in batch,
        }
        if "knowledge_vecs" in batch:
            kv = batch["knowledge_vecs"]
            if isinstance(kv, dict):
                # 多知识源: 每个源分别转移到 device
                kwargs["knowledge_vecs"] = {k: v.to(self.device) for k, v in kv.items()}
            else:
                kwargs["knowledge_vecs"] = kv.to(self.device)
        return kwargs

    def train(self, train_dataset, eval_dataset=None, train_sampler=None):
        tc = self.tc
        train_loader = DataLoader(
            train_dataset,
            batch_size=tc.get("train_batch_size", 16),
            shuffle=train_sampler is None,
            sampler=train_sampler,
            collate_fn=train_dataset.collate_fn,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False,
        )

        accumulation_steps = self._get_effective_accumulation(len(train_loader))
        steps_per_epoch = len(train_loader)
        updates_per_epoch = math.ceil(steps_per_epoch / accumulation_steps)
        new_epochs = tc.get("num_epochs", 10)
        if self.global_step > 0 and self.warmup_steps <= 0:
            self.warmup_steps = tc.get(
                "resume_warmup_steps",
                tc.get("knowledge_warmup_epochs", 1) * updates_per_epoch,
            )
        original_updates = updates_per_epoch * new_epochs
        if self.global_step > 0:
            main_steps_done = max(0, self.global_step - self.warmup_steps)
            remaining_updates = max(1, original_updates - main_steps_done)
            total_steps = remaining_updates
            new_epochs = max(1, math.ceil(remaining_updates / updates_per_epoch))
            logger.info("断点恢复: global_step=%d, warmup_steps=%d, 剩余更新=%d, 剩余epoch约=%d",
                        self.global_step, self.warmup_steps, remaining_updates, new_epochs)
        else:
            total_steps = original_updates

        self._create_scheduler(total_steps)
        self.total_training_steps = total_steps

        if self._saved_scheduler_state is not None:
            try:
                self.scheduler.load_state_dict(self._saved_scheduler_state)
            except Exception:
                self._fast_forward_scheduler()
        else:
            self._saved_scheduler_state = None

        logging_steps = tc.get("logging_steps", 10)
        eval_steps = tc.get("eval_steps", 100)
        checkpoint_save_steps = tc.get("checkpoint_save_steps", 0)

        fgm_epsilon = tc.get("fgm_epsilon", 0.0)
        fgm_start_epoch = tc.get("fgm_start_epoch", 0)
        logger.info(
            "对抗训练 FGM: %s (epsilon=%.2f, start_epoch=%d)",
            "启用" if fgm_epsilon > 0 else "关闭", fgm_epsilon, fgm_start_epoch,
        )
        logger.info(
            "开始训练: epochs=%d, steps/epoch=%d, updates/epoch=%d, total=%d (global_step=%d)",
            new_epochs, steps_per_epoch, updates_per_epoch, total_steps, self.global_step,
        )
        logger.info(
            "设备: %s | FP16: %s | 梯度累积: %d",
            self.device, self.scaler is not None, accumulation_steps,
        )
        if torch.cuda.is_available():
            print_gpu_memory()

        # GateCE 线性退火（从 config 读取，支持消融实验）
        self._gate_ce_start = tc.get("gate_ce_start", 0.02)
        self._gate_ce_end = tc.get("gate_ce_end", 0.005)
        if hasattr(self.model, "gate_ce_weight"):
            self.model.gate_ce_weight = self._gate_ce_start
            logger.info("GateCE 线性退火: %.4f -> %.4f", self._gate_ce_start, self._gate_ce_end)

        # 知识模块预热训练（BERT 冻结）
        use_knowledge = train_dataset.knowledge is not None and train_dataset.knowledge.is_built()
        if use_knowledge and self.global_step == 0:
            self._knowledge_warmup(train_dataset, eval_dataset)
        elif use_knowledge:
            self.model.encoder.freeze_encoder(False)
            logger.info("断点恢复: 跳过知识预热，直接继续主训练")

        self._main_training_started = True
        should_stop = False
        for epoch in range(new_epochs):
            self.model.train()
            epoch_loss = 0.0
            epoch_tokens = 0

            progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}")
            for step, batch in enumerate(progress_bar):
                kwargs = self._build_model_kwargs(batch)

                if self.scaler:
                    with torch.amp.autocast("cuda"):
                        outputs = self.model(**kwargs)
                        loss = outputs["loss"] / accumulation_steps
                    self.scaler.scale(loss).backward()
                else:
                    outputs = self.model(**kwargs)
                    loss = outputs["loss"] / accumulation_steps
                    loss.backward()

                batch_tokens = kwargs["attention_mask"].sum().item()
                epoch_loss += outputs["loss"].item()
                epoch_tokens += batch_tokens

                if (step + 1) % accumulation_steps == 0 or (step + 1) == len(train_loader):
                    # FGM 对抗训练
                    fgm_epsilon = tc.get("fgm_epsilon", 0.0)
                    fgm_enabled = fgm_epsilon > 0 and epoch >= fgm_start_epoch
                    if fgm_enabled:
                        self._fgm_attack(kwargs, epsilon=fgm_epsilon)

                    if self.scaler:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), tc.get("max_grad_norm", 1.0))
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), tc.get("max_grad_norm", 1.0))
                        self.optimizer.step()

                    self.scheduler.step()
                    if self.ema is not None and self.best_f1 >= self.ema_start_f1:
                        if self._ema_reset_pending:
                            self.ema.reset()
                            self._ema_reset_pending = False
                        self.ema.update()
                    self.model.zero_grad()
                    self.global_step += 1
                    current_lr = self.scheduler.get_last_lr()[0]

                    # 注(2026-11-27): 依用户要求，训练不再保存 checkpoint-latest.pt（仅保留 best_model.pt）

                    # GateCE 权重线性退火
                    if hasattr(self.model, "gate_ce_weight"):
                        progress = min(1.0, self.global_step / total_steps)
                        linear_decay = 1.0 - progress
                        self.model.gate_ce_weight = self._gate_ce_end + (self._gate_ce_start - self._gate_ce_end) * linear_decay

                    progress_bar.set_postfix({
                        "loss": f"{loss.item() * accumulation_steps:.4f}",
                        "lr": f"{current_lr:.2e}",
                    })

                    if self.global_step % logging_steps == 0 and outputs.get("loss") is not None:
                        gate_ce = outputs.get("gate_ce_loss")
                        span_l = outputs.get("span_loss")
                        scene_b = outputs.get("scene_boundary_loss")
                        loss_parts = [f"Loss={outputs['loss'].item():.4f}"]
                        if gate_ce is not None:
                            loss_parts.append(f"GateCE={gate_ce.item():.4f}")
                        if span_l is not None:
                            loss_parts.append(f"Span={span_l.item():.4f}")
                        if scene_b is not None:
                            loss_parts.append(f"SceneB={scene_b.item():.4f}")
                        loss_parts.append(f"LR={current_lr:.2e}")
                        logger.info("Step %d: %s", self.global_step, " ".join(loss_parts))

                    # Per-component loss breakdown (每 500 步一次)
                    if self.global_step % 500 == 0 and outputs.get("loss") is not None:
                        nll = outputs.get("loss").item()
                        ce = outputs.get("gate_ce_loss")
                        sl = outputs.get("span_loss")
                        sb = outputs.get("scene_boundary_loss")
                        report = f"Loss breakdown (step {self.global_step}): total={nll:.4f}(per-token)"
                        if ce: report += f", GateCE={ce.item():.4f}"
                        if sl: report += f", Span={sl.item():.4f}"
                        if sb: report += f", SceneB={sb.item():.4f}"
                        logger.info(report)

                    if eval_dataset is not None and self.global_step % eval_steps == 0:
                        f1, early_stop = self._evaluate(eval_dataset)
                        if early_stop:
                            should_stop = True
                            logger.info("Early stopping triggered! 最佳 F1: %.4f", self.best_f1)
                            break

            per_token_loss = epoch_loss / max(epoch_tokens, 1)
            logger.info("Epoch %d 完成, avg_loss=%.4f (total_loss=%.1f, tokens=%d)",
                        epoch + 1, per_token_loss, epoch_loss, epoch_tokens)

            # SWA: 从 swa_start_epoch 开始累加权重
            if self.swa_enabled and epoch + 1 >= self.swa_start_epoch:
                self._update_swa()
            if torch.cuda.is_available():
                print_gpu_memory()

            # 检查是否因 early stopping 提前退出
            if should_stop:
                break

        # 注(2026-11-27): 不再保存 final_model.pt；仅保留 best_model.pt（及各可选 EMA/平均模型）
        self._save_high_f1_average()
        self._save_ema_model()
        # 打印 dual-gate 收敛值（word_gate + hownet_gate）
        for gate_name in ["word_gate", "hownet_gate", "gazetteer_word_gate"]:
            if hasattr(self.model, gate_name):
                gate = getattr(self.model, gate_name).detach()
                gate_tanh = torch.tanh(gate)
                pos_ratio = (gate_tanh > 0.01).float().mean().item()
                neg_ratio = (gate_tanh < -0.01).float().mean().item()
                logger.info(
                    "%s: mean=%.4f, std=%.4f, pos=%.1f%%, neg=%.1f%% (%s)",
                    gate_name, gate_tanh.mean().item(), gate_tanh.std().item(),
                    pos_ratio * 100, neg_ratio * 100,
                    "生效" if pos_ratio > 0.05 else "基本未生效"
                )

        if self.tc.get("save_final", False):
            final_dir = self.tc.get("output_dir", "outputs")
            os.makedirs(final_dir, exist_ok=True)
            final_path = os.path.join(final_dir, "final_model.pt")
            torch.save(
                {
                    "model_state_dict": {k: v.detach().clone()
                                         for k, v in self.model.state_dict().items()},
                    "config": self.config,
                    "best_f1": self.best_f1,
                    "epochs_done": self.tc.get("num_epochs", 0),
                },
                final_path,
            )
            logger.info("最终 checkpoint 已保存: %s", final_path)
        logger.info("训练完成! 最佳 F1: %.4f", self.best_f1)

    def _fast_forward_scheduler(self):
        max_steps = getattr(self.scheduler, "num_training_steps", None)
        if max_steps is None:
            max_steps = self.global_step
        steps = min(self.global_step, max_steps)
        for _ in range(steps):
            self.scheduler.step()
        lr = self.scheduler.get_last_lr()
        if isinstance(lr, list):
            lr = lr[0]
        logger.info("Scheduler fast-forwarded: step=%d, LR=%.2e", self.global_step, lr)

    def _knowledge_warmup(self, train_dataset, eval_dataset=None):
        """知识编码器预热：冻结 BERT，训练知识投影 + gate_predictor
        
        仅使用重建损失和 gate_predictor CE 损失，不训练 CRF。
        gate_predictor 从 BERT 语义特征中学习识别实体类型。
        """
        tc = self.tc
        warmup_epochs = tc.get("knowledge_warmup_epochs", 1)

        if warmup_epochs <= 0:
            return

        logger.info("=" * 50)
        logger.info("知识模块预热: %d epochs (BERT 冻结, 重建+Gate)", warmup_epochs)
        logger.info("=" * 50)

        self.model.encoder.freeze_encoder(True)

        # 收集知识模块参数：双通道编码器 + 投影层 + gate_predictor + 融合权重
        warmup_module_names = (
            "word_knowledge_encoder", "hownet_knowledge_encoder",
            "word_knowledge_to_hidden", "hownet_knowledge_to_hidden",
            "gate_predictor",
        )
        knowledge_warmup_params = []
        for name, module in self.model.named_children():
            if name in warmup_module_names:
                knowledge_warmup_params.extend([p for p in module.parameters() if p.requires_grad])
        # 收集直接 nn.Parameter: word_gate, hownet_gate, fusion_weight_word, fusion_weight_hownet
        child_param_ids = set()
        for name, module in self.model.named_children():
            for p in module.parameters():
                child_param_ids.add(id(p))
        for p in self.model.parameters():
            if p.requires_grad and id(p) not in child_param_ids:
                knowledge_warmup_params.append(p)

        warmup_lr = tc.get("knowledge_lr", 3e-4)
        warmup_optimizer = torch.optim.AdamW(knowledge_warmup_params, lr=warmup_lr, weight_decay=0.0)

        train_loader = DataLoader(
            train_dataset,
            batch_size=tc.get("train_batch_size", 16),
            shuffle=True,
            collate_fn=train_dataset.collate_fn,
            num_workers=0,
            pin_memory=True if torch.cuda.is_available() else False,
        )

        # 双通道重建解码器（词向量和义原各有自己的维度）
        ks = getattr(train_dataset, "knowledge_sources", {}) or {}
        recon_decoders = {}
        if hasattr(self.model, "word_knowledge_encoder") and "word_vector" in ks:
            wv_input_dim = ks["word_vector"].embedding_dim
            wv_knowledge_dim = self.model.word_knowledge_encoder.knowledge_dim
            recon_decoders["word_vector"] = nn.Linear(wv_knowledge_dim, wv_input_dim).to(self.device)
            warmup_optimizer.add_param_group({
                "params": recon_decoders["word_vector"].parameters(), "lr": warmup_lr, "weight_decay": 0.0,
            })
        if hasattr(self.model, "hownet_knowledge_encoder") and "hownet" in ks:
            hn_input_dim = ks["hownet"].sememe_dim
            hn_knowledge_dim = self.model.hownet_knowledge_encoder.knowledge_dim
            recon_decoders["hownet"] = nn.Linear(hn_knowledge_dim, hn_input_dim).to(self.device)
            warmup_optimizer.add_param_group({
                "params": recon_decoders["hownet"].parameters(), "lr": warmup_lr, "weight_decay": 0.0,
            })

        self.model.train()
        for epoch in range(warmup_epochs):
            epoch_recon_loss = 0.0
            epoch_gate_loss = 0.0
            for step, batch in enumerate(train_loader):
                kwargs = self._build_model_kwargs(batch)
                knowledge_vecs = kwargs["knowledge_vecs"]

                # 1. 双通道重建损失
                recon_loss = torch.tensor(0.0, device=self.device)
                if isinstance(knowledge_vecs, dict):
                    if "word_vector" in knowledge_vecs and "word_vector" in recon_decoders:
                        wv_hidden = self.model.word_knowledge_encoder(knowledge_vecs["word_vector"])
                        wv_recon = recon_decoders["word_vector"](wv_hidden)
                        recon_loss = recon_loss + torch.nn.functional.mse_loss(wv_recon, knowledge_vecs["word_vector"])
                    if "hownet" in knowledge_vecs and "hownet" in recon_decoders:
                        hn_hidden = self.model.hownet_knowledge_encoder(knowledge_vecs["hownet"])
                        hn_recon = recon_decoders["hownet"](hn_hidden)
                        recon_loss = recon_loss + torch.nn.functional.mse_loss(hn_recon, knowledge_vecs["hownet"])
                else:
                    # 向后兼容：单张量知识
                    k_hidden = self.model.word_knowledge_encoder(knowledge_vecs)
                    recon = recon_decoders.get("word_vector", list(recon_decoders.values())[0])(k_hidden)
                    recon_loss = torch.nn.functional.mse_loss(recon, knowledge_vecs)

                # 2. gate_predictor 实体类型识别损失
                with torch.no_grad():
                    semantic_hidden = self.model.encoder(kwargs["input_ids"], kwargs["attention_mask"])
                gate_logits = self.model.gate_predictor(semantic_hidden)
                mask = kwargs["attention_mask"].bool()
                gate_ce_loss = torch.nn.functional.cross_entropy(
                    gate_logits[mask].view(-1, self.model.num_labels),
                    kwargs["labels"][mask].view(-1),
                    reduction="mean",
                )

                loss = recon_loss + 0.05 * gate_ce_loss
                warmup_optimizer.zero_grad()
                loss.backward()
                warmup_optimizer.step()
                epoch_recon_loss += recon_loss.item()
                epoch_gate_loss += gate_ce_loss.item()

            avg_recon = epoch_recon_loss / len(train_loader)
            avg_gate = epoch_gate_loss / len(train_loader)
            logger.info("Warmup Epoch %d/%d: Recon=%.4f, GateCE=%.4f",
                        epoch + 1, warmup_epochs, avg_recon, avg_gate)

            if eval_dataset is not None:
                _, _ = self._evaluate(eval_dataset)

        self.model.encoder.freeze_encoder(False)

        accumulation_steps = self._get_effective_accumulation(len(train_loader))
        warmup_steps = warmup_epochs * math.ceil(
            len(train_loader) / accumulation_steps
        )
        self.warmup_steps = warmup_steps
        self.global_step += warmup_steps

        # 主训练 scheduler: 预热结束后从头开始，linear 调度从 0 步 warmup
        # 注意: 调度总预算 = 主训练步数 + 预热步数，否则 fast_forward 后主训练
        # 最后 warmup_steps 个 update 的学习率会提前衰减到 0
        if self.tc.get("cosine_schedule", True):
            self._create_scheduler(0)  # cosine ignores total_steps
        else:
            self._create_scheduler(getattr(self, "total_training_steps", 0) + warmup_steps)
            self._fast_forward_scheduler()
        logger.info("知识模块预热完成，BERT 已解冻 (warmup_steps=%d, global_step=%d, LR=%.2e)",
                    warmup_steps, self.global_step, self.scheduler.get_last_lr()[0])

    def _fgm_attack(self, kwargs, epsilon=0.1):
        """FGM 对抗训练：单步扰动，比PGD更稳定，不与CRF冲突"""
        embed = self.model.encoder.backbone.embeddings.word_embeddings
        if embed.weight.grad is None:
            return

        # 以当前梯度符号作为扰动方向 (grads 已被 scaler.unscale_)
        delta = epsilon * embed.weight.grad.detach().sign()

        # 添加扰动
        with torch.no_grad():
            embed.weight.data += delta

        # 对抗前向 + 反向 (对抗梯度累加到正常梯度上，不清零)
        outputs_adv = self.model(**kwargs)
        loss_adv = outputs_adv["loss"]
        loss_adv.backward()

        # 恢复原始权重
        with torch.no_grad():
            embed.weight.data -= delta

    def _evaluate(self, eval_dataset):
        from src.training.evaluator import Evaluator
        evaluator = Evaluator(self.model, self.config)
        results = evaluator.evaluate(eval_dataset, threshold=0.1, add_missing_scene=True)
        self.model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        f1 = results.get("strict", {}).get("f1", 0.0)
        patience = self.tc.get("early_stopping_patience", 0)
        if self._main_training_started:
            self._consider_avg_checkpoint(f1)

        min_delta = self.tc.get("early_stopping_min_delta", 0.0)
        if f1 > self.best_f1 + min_delta:
            self.best_f1 = f1
            self._patience_counter = 0
            if self.ema is not None and self.best_f1 >= self.ema_start_f1:
                self._ema_reset_pending = True
            self._save_checkpoint(-1, self.global_step, is_best=True)
            logger.info("评估 F1 (严格): %.4f, 最佳: %.4f (新纪录)", f1, self.best_f1)
        else:
            if patience > 0:
                self._patience_counter += 1
                logger.info("评估 F1 (严格): %.4f, 最佳: %.4f (patience=%d/%d)",
                           f1, self.best_f1, self._patience_counter, patience)
            else:
                logger.info("评估 F1 (严格): %.4f, 最佳: %.4f", f1, self.best_f1)

        return f1, patience > 0 and self._patience_counter >= patience

    def _consider_avg_checkpoint(self, f1):
        """按固定步长采样高 F1 checkpoint，最终只保留 top-K。"""
        if self.avg_checkpoint_count <= 0:
            return
        min_f1 = self.tc.get("avg_checkpoint_min_f1", 0.0)
        if f1 < min_f1:
            return
        interval = max(1, self.tc.get("avg_checkpoint_interval", 1000))
        interval_ok = self.global_step - self._last_avg_checkpoint_step >= interval
        is_new_best = f1 > self.best_f1
        if not interval_ok and not is_new_best:
            return

        entries = self._avg_candidates
        if len(entries) < self.avg_checkpoint_count or f1 > entries[-1]["f1"]:
            path = os.path.join(
                self.avg_checkpoint_dir,
                f"ckpt-{self.global_step:06d}-{f1:.4f}.pt",
            )
            state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
            torch.save({"f1": f1, "step": self.global_step, "model_state_dict": state}, path)
            entries.append({"f1": f1, "path": path, "step": self.global_step})
            entries.sort(key=lambda e: e["f1"], reverse=True)
            while len(entries) > self.avg_checkpoint_count:
                removed = entries.pop()
                if os.path.exists(removed["path"]):
                    os.remove(removed["path"])
            self._last_avg_checkpoint_step = self.global_step
            logger.info(
                "High-F1 checkpoint candidate: step=%d F1=%.4f (%d/%d)",
                self.global_step, f1, len(entries), self.avg_checkpoint_count,
            )

    def _save_high_f1_average(self):
        """对最后保存的 top-K 高 F1 checkpoint 做参数平均。"""
        if not self._avg_candidates:
            logger.warning("没有可用的高 F1 checkpoint，跳过 avg_model 生成")
            return

        entries = list(self._avg_candidates)
        source_summary = [
            {"step": e.get("step", 0), "f1": round(e["f1"], 4)} for e in entries
        ]
        logger.info("开始平均高 F1 checkpoint: %s", source_summary)

        first_state = torch.load(entries[0]["path"], map_location="cpu")["model_state_dict"]
        avg_state = {}
        for key, value in first_state.items():
            if value.is_floating_point():
                avg_state[key] = value.clone().float()
            else:
                avg_state[key] = value.clone()

        for entry in entries[1:]:
            state = torch.load(entry["path"], map_location="cpu")["model_state_dict"]
            for key, value in state.items():
                if key not in avg_state:
                    continue
                if value.is_floating_point():
                    avg_state[key] += value.float()

        for key, value in avg_state.items():
            if value.is_floating_point():
                avg_state[key] = value / len(entries)

        output_path = os.path.join(self.tc.get("output_dir", "outputs"), "avg_model.pt")
        torch.save(
            {
                "model_state_dict": avg_state,
                "f1_sources": source_summary,
                "best_f1": self.best_f1,
                "config": self.config,
            },
            output_path,
        )
        logger.info("高 F1 checkpoint 平均已保存: %s", output_path)

    def _update_swa(self):
        """累加 SWA 权重平均"""
        if not self.swa_enabled:
            return
        if self.swa_state_dict is None:
            self.swa_state_dict = {k: v.clone().detach() for k, v in self.model.state_dict().items()}
            self.swa_count = 1
        else:
            self.swa_count += 1
            for k in self.swa_state_dict:
                self.swa_state_dict[k] = (self.swa_state_dict[k] * (self.swa_count - 1) +
                                           self.model.state_dict()[k].clone().detach()) / self.swa_count

    def _save_ema_model(self):
        """保存 EMA 平滑模型"""
        if self.ema is None:
            return
        output_dir = self.tc.get("output_dir", "outputs")
        path = os.path.join(output_dir, "ema_model.pt")
        self.ema.apply_shadow()
        save_dict = {
            "model_state_dict": self.model.state_dict(),
            "ema_decay": self.tc.get("ema_decay", 0.9995),
            "best_f1": self.best_f1,
            "config": self.config,
        }
        torch.save(save_dict, path)
        self.ema.restore()
        logger.info("EMA 模型已保存: %s", path)

    def _save_checkpoint(self, epoch, step, is_final=False, is_best=False, save_path=None):
        """保存模型。2026-11-27 起：仅保存 best_model.pt（或显式 save_path）；
        is_final / 周期性 checkpoint 已停用（依用户要求不保留 final_model.pt 与 checkpoint-latest.pt）。"""
        output_dir = self.tc.get("output_dir", "outputs")
        if save_path:
            path = save_path
        elif is_best:
            path = os.path.join(output_dir, "best_model.pt")
        else:
            return  # 不再保存 final/周期 checkpoint

        save_dict = {
            "epoch": epoch,
            "step": step,
            "global_step": self.global_step,
            "warmup_steps": self.warmup_steps,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_f1": self.best_f1,
            "config": self.config,
        }
        if self.scheduler is not None:
            try:
                save_dict["scheduler_state_dict"] = self.scheduler.state_dict()
            except Exception:
                pass
        torch.save(save_dict, path)
        logger.info("模型已保存: %s", path)

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.best_f1 = checkpoint.get("best_f1", 0.0)
        self.global_step = checkpoint.get("global_step", checkpoint.get("step", 0))
        self.warmup_steps = checkpoint.get("warmup_steps", 0)
        if self.warmup_steps <= 0:
            self.warmup_steps = self.tc.get("resume_warmup_steps", 0)
        if "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
            self._saved_scheduler_state = checkpoint["scheduler_state_dict"]
        logger.info("Checkpoint loaded: %s (step=%d, best_f1=%.4f)",
                    path, self.global_step, self.best_f1)
        return checkpoint
