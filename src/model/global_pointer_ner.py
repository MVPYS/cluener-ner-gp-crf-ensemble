# -*- coding: utf-8 -*-
"""GlobalPointer NER 模型（RoPE 多头指针解码）

参考: 苏剑林《GlobalPointer：用统一的方式处理嵌套和非嵌套NER》
架构: RoBERTa 编码 → Linear 投影 q/k (heads=实体类型数, inner_dim=64)
      → RoPE 旋转位置编码 → 每类型一个 (start,end) 打分矩阵
解码: s[i,j] > 0 的 span 即为该类型实体（天然支持嵌套/长实体）
"""
import logging
import math

import torch
import torch.nn as nn

from src.data.dataset import NERDataset
from src.encoder import RoBERTaEncoder

logger = logging.getLogger(__name__)


def sinusoidal_position_embedding(seq_len, output_dim, device):
    """RoPE 位置编码缓存: [seq_len, output_dim] (sin/cos 交错)"""
    position_ids = torch.arange(0, seq_len, dtype=torch.float, device=device).unsqueeze(-1)
    indices = torch.arange(0, output_dim // 2, dtype=torch.float, device=device)
    indices = torch.pow(10000.0, -2 * indices / output_dim)
    embeddings = position_ids * indices                      # [L, d/2]
    embeddings = torch.stack([embeddings.sin(), embeddings.cos()], dim=-1)  # [L, d/2, 2]
    return embeddings.reshape(seq_len, output_dim)           # [L, d] sin/cos 交错


def apply_rotary(x, sin_cos):
    """对 [B, L, H, d] 应用 RoPE（苏剑林原版：相邻元素配对）。
    sin_cos: [L, d] 交错布局 [sin0, cos0, sin1, cos1, ...]
    """
    sin_cos = sin_cos[None, :, None, :]                      # [1, L, 1, d]
    cos = sin_cos[..., 1::2].repeat_interleave(2, dim=-1)    # cos 逐对复制
    sin = sin_cos[..., 0::2].repeat_interleave(2, dim=-1)    # sin 逐对复制
    x2 = torch.stack([-x[..., 1::2], x[..., ::2]], dim=-1).reshape_as(x)
    return x * cos + x2 * sin


def multilabel_categorical_crossentropy(y_true, y_pred):
    """多标签交叉熵（logsumexp 形式，自动处理正负样本不平衡）
    y_true: [..., N] 0/1
    y_pred: [..., N] 打分
    """
    y_pred = (1 - 2 * y_true) * y_pred
    y_pred_neg = y_pred - y_true * 1e12
    y_pred_pos = y_pred - (1 - y_true) * 1e12
    zeros = torch.zeros_like(y_pred[..., :1])
    y_pred_neg = torch.cat([y_pred_neg, zeros], dim=-1)
    y_pred_pos = torch.cat([y_pred_pos, zeros], dim=-1)
    neg_loss = torch.logsumexp(y_pred_neg, dim=-1)
    pos_loss = torch.logsumexp(y_pred_pos, dim=-1)
    return neg_loss + pos_loss


class GlobalPointerNERModel(nn.Module):
    """RoBERTa + GlobalPointer 解码

    config["model"]:
        encoder_name / local_model_path / dropout / gradient_checkpointing
        gp_inner_dim (默认 64)
    config["training"]:
        max_seq_length
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        mc = config.get("model", {})

        # RoBERTaEncoder 依赖 LOCAL_MODEL_PATH 环境变量定位本地权重
        import os
        local_model_path = mc.get("local_model_path", "data/models/chinese-roberta-wwm-ext")
        if os.path.exists(os.path.join(local_model_path, "pytorch_model.bin")) or \
           os.path.exists(os.path.join(local_model_path, "model.safetensors")):
            os.environ["LOCAL_MODEL_PATH"] = local_model_path

        self.encoder = RoBERTaEncoder(
            model_name=mc.get("encoder_name", "chinese-roberta-wwm-ext-large"),
            dropout=mc.get("dropout", 0.1),
            local_files_only=mc.get("local_files_only", True),
        )
        hidden_size = self.encoder.get_hidden_size()
        self.num_entity_types = len(NERDataset.ENTITY2ID)  # 10
        self.inner_dim = int(mc.get("gp_inner_dim", 64))
        self.heads = self.num_entity_types

        self.dense = nn.Linear(hidden_size, self.heads * self.inner_dim * 2)

        # === 知识增强模块（四通道 + 逐类型门控，命名统一 k_ 前缀便于优化器分组） ===
        # 通道1: 词向量 (300d -> 128 -> 1024)，注入 BERT 中间层表示
        from src.knowledge import KnowledgeEncoder
        knowledge_dim = int(mc.get("knowledge_dim", 128))
        word_input_dim = int(mc.get("word_embed_dim", 300))
        self.k_word_encoder = KnowledgeEncoder(
            input_dim=word_input_dim, knowledge_dim=knowledge_dim, dropout=mc.get("dropout", 0.1))
        self.k_word_to_hidden = nn.Linear(knowledge_dim, hidden_size)

        # 通道2: HowNet 义原 (64d -> 128 -> 1024)，注入顶层表示
        sememe_dim = int(mc.get("sememe_dim", 64))
        self.k_hownet_encoder = KnowledgeEncoder(
            input_dim=sememe_dim, knowledge_dim=knowledge_dim, dropout=mc.get("dropout", 0.1))
        self.k_hownet_to_hidden = nn.Linear(knowledge_dim, hidden_size)

        # 通道3: Gazetteer 地名词典 (8 类型可学习 embedding -> 128)，并入词向量通道
        gaz_vocab = int(mc.get("gazetteer_vocab", 8))
        gaz_dim = int(mc.get("gazetteer_dim", 64))
        self.k_gaz_embedding = nn.Embedding(gaz_vocab, gaz_dim, padding_idx=0)
        self.k_gaz_to_word = nn.Linear(gaz_dim, knowledge_dim)

        # 通道4: GeoNames 地理知识图谱 (128 -> 64 -> 128)，并入词向量通道
        geo_dim = int(mc.get("geonames_dim", 128))
        self.k_geonames_encoder = nn.Sequential(
            nn.Linear(geo_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(mc.get("dropout", 0.1)))
        self.k_geonames_to_word = nn.Linear(64, knowledge_dim)

        # 通道5: OpenConcepts 实体概念知识图谱 (128 -> 64 -> 128)，并入词向量通道
        # 开关关闭时不创建模块，结构与旧 checkpoint 完全一致 (兼容 strict 加载/消融)
        self._openconcepts_enabled = bool(mc.get("openconcepts_enabled", True))
        if self._openconcepts_enabled:
            oc_dim = int(mc.get("openconcepts_dim", 128))
            self.k_openconcepts_encoder = nn.Sequential(
                nn.Linear(oc_dim, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(mc.get("dropout", 0.1)))
            self.k_openconcepts_to_word = nn.Linear(64, knowledge_dim)

        # 通道3.5: Gazetteer 地名词向量 (300d -> 128 -> 1024)，注入顶层表示
        self.k_gazw_encoder = nn.Sequential(
            nn.Linear(word_input_dim, knowledge_dim), nn.LayerNorm(knowledge_dim),
            nn.GELU(), nn.Dropout(mc.get("dropout", 0.1)))
        self.k_gazw_to_hidden = nn.Linear(knowledge_dim, hidden_size)

        # 逐类型门控（10 类型）：受益类型初始化为小正值，其余 0
        # 注(2026-08-20): 与 CRF 版一致，book/game 实测注入有害，初始正门控改为 0
        gate_init = torch.zeros(self.num_entity_types)
        beneficial_eids = [1, 6, 10]  # address, movie, scene
        for eid in beneficial_eids:
            gate_init[eid - 1] = 0.1
        self.k_word_gate = nn.Parameter(gate_init.clone())
        self.k_hownet_gate = nn.Parameter(gate_init.clone())
        self.k_gazw_gate = nn.Parameter(gate_init.clone())
        # 门控预测器: 每个位置的实体类型 logits（11 类 = O + 10 类型）
        self.k_gate_predictor = nn.Linear(hidden_size, self.num_entity_types + 1)
        self.gp_gate_ce_weight = float(mc.get("gp_gate_ce_weight", 0.02))
        self._gazetteer_word_enabled = bool(mc.get("gazetteer_word_enabled", True))
        self._word_inject_layer = int(mc.get("word_inject_layer", 6))
        self._gazetteer_weight = float(mc.get("gazetteer_weight", 0.1))
        self._geonames_weight = float(mc.get("geonames_weight", 0.1))
        self._openconcepts_weight = float(mc.get("openconcepts_weight", 0.1))
        self._word_vector_weight = float(mc.get("word_vector_weight", 1.0))

        self._rope_cache = None
        self._rope_len = 0

        # Tokenizer 仅用于 predict() 方便调试（逐字级，与训练口径一致）
        import os
        tk_path = mc.get("local_model_path", "data/models/bert-base-chinese")
        if os.path.exists(os.path.join(tk_path, "vocab.txt")):
            from src.data.char_tokenizer import CharTokenizer
            self.tokenizer = CharTokenizer.from_model_path(tk_path)
        else:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                mc.get("encoder_name", "bert-base-chinese"), local_files_only=True)

        self.ID2ENTITY = NERDataset.ID2ENTITY

    def _rope(self, seq_len, device):
        if self._rope_cache is None or self._rope_len < seq_len or self._rope_cache.device != device:
            self._rope_cache = sinusoidal_position_embedding(seq_len, self.inner_dim, device)
            self._rope_len = seq_len
        return self._rope_cache[:seq_len]

    def _gate(self, hidden, gate_params):
        """逐位置门控标量: softmax(类型 logits[1:]) · tanh(gate_params) -> [B, L, 1]"""
        logits = self.k_gate_predictor(hidden)                 # [B, L, 11]
        type_logits = logits[..., 1:]                          # [B, L, 10]
        w = torch.softmax(type_logits, dim=-1)                 # [B, L, 10]
        g = (w * torch.tanh(gate_params)).sum(dim=-1)          # [B, L]
        return g.unsqueeze(-1)                                 # [B, L, 1]

    def _inject_knowledge(self, semantic_hidden, all_hidden, knowledge_vecs):
        """多通道知识注入（带门控残差），返回注入后的 hidden [B, L, H]
        配置共 5 个槽位；word_vector 缺失时实际生效 4 个通道（HowNet+Gazetteer+GeoNames+OpenConcepts）。"""
        inject_layer = self._word_inject_layer + 1             # all_hidden[0]=embedding, [i]=layer i
        lower_hidden = all_hidden[inject_layer]
        out = semantic_hidden

        # 底层: 词向量 / Gazetteer / GeoNames / OpenConcepts（任一路可用即注入）
        lower_parts = []
        if "word_vector" in knowledge_vecs and knowledge_vecs["word_vector"] is not None:
            lower_parts.append(self._word_vector_weight * self.k_word_encoder(knowledge_vecs["word_vector"]))
        if "gazetteer" in knowledge_vecs and knowledge_vecs["gazetteer"] is not None:
            g_emb = self.k_gaz_embedding(knowledge_vecs["gazetteer"].long())
            lower_parts.append(self._gazetteer_weight * self.k_gaz_to_word(g_emb))
        if "geonames" in knowledge_vecs and knowledge_vecs["geonames"] is not None:
            geo_h = self.k_geonames_encoder(knowledge_vecs["geonames"])
            lower_parts.append(self._geonames_weight * self.k_geonames_to_word(geo_h))
        if (self._openconcepts_enabled
                and "openconcepts" in knowledge_vecs
                and knowledge_vecs["openconcepts"] is not None):
            oc_h = self.k_openconcepts_encoder(knowledge_vecs["openconcepts"])
            lower_parts.append(self._openconcepts_weight * self.k_openconcepts_to_word(oc_h))
        if lower_parts:
            w_hidden = lower_parts[0]
            for part in lower_parts[1:]:
                w_hidden = w_hidden + part
            w_proj = self.k_word_to_hidden(w_hidden)
            out = out + self._gate(lower_hidden, self.k_word_gate) * w_proj

        # 顶层: HowNet 义原 + Gazetteer 地名词向量 → 最终表示的门控残差
        if "hownet" in knowledge_vecs and knowledge_vecs["hownet"] is not None:
            h_proj = self.k_hownet_to_hidden(self.k_hownet_encoder(knowledge_vecs["hownet"]))
            out = out + self._gate(semantic_hidden, self.k_hownet_gate) * h_proj
        if (self._gazetteer_word_enabled
                and "gazetteer_word" in knowledge_vecs
                and knowledge_vecs["gazetteer_word"] is not None):
            g_proj = self.k_gazw_to_hidden(self.k_gazw_encoder(knowledge_vecs["gazetteer_word"]))
            out = out + self._gate(semantic_hidden, self.k_gazw_gate) * g_proj
        return out

    def _scores(self, input_ids, attention_mask, knowledge_vecs=None):
        bert_out = self.encoder(
            input_ids, attention_mask,
            output_hidden_states=(knowledge_vecs is not None),
        )
        if isinstance(bert_out, tuple):
            hidden, all_hidden = bert_out
        else:
            hidden, all_hidden = bert_out, None

        gate_logits = None
        if knowledge_vecs is not None:
            if all_hidden is not None and isinstance(knowledge_vecs, dict):
                hidden = self._inject_knowledge(hidden, all_hidden, knowledge_vecs)
                gate_logits = self.k_gate_predictor(hidden)    # 供 gate CE 辅助监督

        qw_kw = self.dense(hidden)                              # [B, L, heads*inner*2]
        B, L, _ = qw_kw.shape
        qw, kw = qw_kw[..., : self.heads * self.inner_dim], qw_kw[..., self.heads * self.inner_dim :]
        qw = qw.reshape(B, L, self.heads, self.inner_dim)
        kw = kw.reshape(B, L, self.heads, self.inner_dim)

        rope = self._rope(L, qw.device)                         # [L, d]
        qw = apply_rotary(qw, rope)
        kw = apply_rotary(kw, rope)

        # scores[b, t, i, j] = q[b,i,t] · k[b,j,t]
        scores = torch.einsum("blhd,bmhd->bhlm", qw, kw)
        return scores, hidden, gate_logits

    @staticmethod
    def _build_valid_pairs(attention_mask):
        """i<=j 且排除 [CLS](0) 与 [SEP]/pad 位置"""
        B, L = attention_mask.shape
        device = attention_mask.device
        valid_pos = attention_mask.bool()
        valid_pos[:, 0] = False                       # [CLS]
        idx = torch.arange(L, device=device)
        pair_mask = (idx.unsqueeze(1) <= idx.unsqueeze(0))[None, None, :, :]  # [1,1,L,L] i<=j
        pos_mask = valid_pos[:, None, None, :] & valid_pos[:, None, :, None]  # [B,1,L,L]
        return (pos_mask & pair_mask)                 # [B,1,L,L] -> 与 scores 对齐 broadcast

    def _build_gold_matrix(self, labels, attention_mask, B, L, device):
        """BIO 标签 → [B, heads, L, L] 0/1 gold span 矩阵"""
        gold = torch.zeros(B, self.heads, L, L, device=device)
        type_to_head = {eid: eid - 1 for eid in NERDataset.ENTITY2ID.values()}
        for b in range(B):
            seq_len = int(attention_mask[b].sum().item())
            entities = NERDataset.bio_to_entities(labels[b].cpu(), seq_len)
            for start, end, etype in entities:
                tid = NERDataset.ENTITY2ID.get(etype, 0)
                if tid > 0:
                    gold[b, type_to_head[tid], start, end] = 1.0
        return gold

    def _build_position_labels(self, gold, attention_mask):
        """[B, heads, L, L] gold -> [B, L] 位置类型标签（0=O, 1..10=类型），用于 gate CE"""
        B, _, L, _ = gold.shape
        # 位置 i 属于类型 t 的某实体: gold[t, s, e]=1 且 s<=i<=e
        idx = torch.arange(L, device=gold.device)
        pos_in_span = (idx[None, :] >= idx[:, None]) & (idx[None, :] <= idx[:, None])  # [L, L] s<=i<=e
        # [B, L]: 是否存在任意 (t,s,e) 覆盖 i
        pos_label = torch.zeros(B, L, dtype=torch.long, device=gold.device)
        for t in range(self.heads):
            covered = (gold[:, t] * pos_in_span[None, :, :]).sum(dim=-1) > 0  # [B, L]
            pos_label[covered] = t + 1
        return pos_label

    def forward(self, input_ids, attention_mask=None, labels=None, knowledge_vecs=None):
        B, L = input_ids.shape
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        scores, _, gate_logits = self._scores(input_ids, attention_mask, knowledge_vecs)
        loss = None
        gate_ce_loss = None
        if labels is not None:
            valid = self._build_valid_pairs(attention_mask)     # [B,1,L,L]
            gold = self._build_gold_matrix(labels, attention_mask, B, L, device)
            # 将非法位置置为负例并从损失中排除
            y_true = gold * valid
            y_pred = scores.masked_fill(~valid.expand_as(scores), -1e12)
            loss = multilabel_categorical_crossentropy(y_true, y_pred)
            loss = loss.sum(dim=[2]).mean()               # 每 (样本,类型) 平均

            # 门控预测器辅助监督（仅知识增强模式）
            if gate_logits is not None and self.gp_gate_ce_weight > 0:
                pos_label = self._build_position_labels(gold, attention_mask)
                mask = attention_mask.bool()
                gate_ce_loss = torch.nn.functional.cross_entropy(
                    gate_logits[mask], pos_label[mask], reduction="mean")
                loss = loss + self.gp_gate_ce_weight * gate_ce_loss

        return {"loss": loss, "scores": scores, "hidden_states": None, "gate_ce_loss": gate_ce_loss}

    def decode(self, scores, attention_mask, threshold=0.0):
        """scores: [1, heads, L, L] → [(char_start, char_end, type), ...] 字符坐标"""
        B, H, L, _ = scores.shape
        seq_len = int(attention_mask.sum().item())
        device = scores.device
        s = scores[0]                                        # [H, L, L]
        idx = torch.arange(L, device=device)
        valid = (idx[:, None] <= idx[None, :])               # i <= j
        valid[0, :] = False                                  # [CLS]
        valid[:, 0] = False
        valid[seq_len - 1:, :] = False                       # [SEP] 与 pad
        valid[:, seq_len - 1:] = False
        s = s.masked_fill(~valid[None], -1e9)
        hits = (s > threshold).nonzero()                     # [N, 3] (head, i, j)
        return [(int(i) - 1, int(j) - 1, self.ID2ENTITY.get(int(t) + 1, "O"))
                for t, i, j in hits.tolist()]

    def predict(self, text, max_seq_length=128, threshold=0.0):
        self.eval()
        encoding = self.tokenizer(
            text, max_length=max_seq_length, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        device = next(self.parameters()).device
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)
        with torch.no_grad():
            outputs = self.forward(input_ids=input_ids, attention_mask=attention_mask)
        spans = self.decode(outputs["scores"], attention_mask[0], threshold=threshold)
        return [{"text": text[s:e + 1], "type": t, "start": s, "end": e, "score": 1.0}
                for s, e, t in spans]
