"""知识增强 NER — BERT + 知识 + CRF 序列标注模型
BERT 编码 →（词向量知识增强）→ Linear → CRF → BIO 标签
"""
import torch
import torch.nn as nn
from transformers import AutoTokenizer
import os
import logging

from src.data.dataset import NERDataset
from src.encoder import RoBERTaEncoder
from src.knowledge import KnowledgeEncoder
from src.knowledge.gazetteer_client import (
    postprocess_address_entities,
    postprocess_scene_entities,
)
from src.model.crf import CRF
from src.span_detector import SpanRepresentation, SpanClassifier

logger = logging.getLogger(__name__)


class NERModel(nn.Module):
    # 实体类型权重：给弱类型更高权重以平衡训练
    # scene/address/book/movie 在词向量方案下表现较弱
    # 按类型加权: address/game 始终是最弱类型，提高 Focal Loss 权重
    _TYPE_WEIGHTS = {
        1: 8.0,   # address (最弱类型，继续提高权重)
        2: 3.0,   # book (当前最弱类型，提高权重)
        3: 1.5,   # company (R-Drop 导致下跌，提高权重)
        4: 3.0,   # game (第二弱类型，中度加权)
        5: 1.0,   # government
        6: 1.5,   # movie
        7: 1.0,   # name
        8: 2.0,   # organization (当前最弱类型，提高权重)
        9: 2.0,   # position (多 seed 集成中偏弱，提高权重)
        10: 4.0,  # scene (地址类实体，提高权重)
    }
    def __init__(self, config: dict, knowledge=None):
        super().__init__()
        self.config = config
        mc = config.get("model", {})

        local_files_only = mc.get("local_files_only", True)
        local_model_path = mc.get("local_model_path", "data/models/bert-base-chinese")
        if os.path.exists(os.path.join(local_model_path, "pytorch_model.bin")):
            os.environ["LOCAL_MODEL_PATH"] = local_model_path

        # 编码层
        self.encoder = RoBERTaEncoder(
            model_name=mc.get("encoder_name", "chinese-roberta-wwm-ext"),
            dropout=mc.get("dropout", 0.1),
            local_files_only=local_files_only,
        )
        hidden_size = self.encoder.get_hidden_size()
        self.num_labels = mc.get("num_labels", 21)

        # === 知识增强模块（双通道：词向量 + HowNet 义原） ===
        knowledge_dim = mc.get("knowledge_dim", 128)

        # 通道1: 词向量 (300d → knowledge_dim)
        word_input_dim = mc.get("word_embed_dim", 300)
        self.word_knowledge_encoder = KnowledgeEncoder(
            input_dim=word_input_dim,
            knowledge_dim=knowledge_dim,
            dropout=mc.get("dropout", 0.1),
        )
        self.word_knowledge_to_hidden = nn.Linear(knowledge_dim, hidden_size)

        # 通道2: HowNet 义原 (64d → knowledge_dim)
        sememe_dim = mc.get("sememe_dim", 64)
        self.hownet_knowledge_encoder = KnowledgeEncoder(
            input_dim=sememe_dim,
            knowledge_dim=knowledge_dim,
            dropout=mc.get("dropout", 0.1),
        )
        self.hownet_knowledge_to_hidden = nn.Linear(knowledge_dim, hidden_size)

        # 通道3: Gazetteer 地址地名词典 (learnable embedding: 8 types -> 64d)
        gazetteer_vocab = mc.get("gazetteer_vocab", 8)
        gazetteer_dim = mc.get("gazetteer_dim", 64)
        self.gazetteer_embedding = nn.Embedding(gazetteer_vocab, gazetteer_dim, padding_idx=0)
        self.gazetteer_to_word = nn.Linear(gazetteer_dim, knowledge_dim)  # -> 128d 对齐知识编码

        # 通道3.5: Gazetteer 地名词向量 (place name word embedding -> knowledge_dim)
        word_embed_dim = mc.get("word_embed_dim", 300)
        self.gazetteer_word_encoder = nn.Sequential(
            nn.Linear(word_embed_dim, knowledge_dim),
            nn.LayerNorm(knowledge_dim),
            nn.GELU(),
            nn.Dropout(mc.get("dropout", 0.1)),
        )
        self.gazetteer_word_to_hidden = nn.Linear(knowledge_dim, hidden_size)
        # Gazetteer 词向量门控: 仅对 address 类型初始正门控
        gaz_w_gate_init = torch.zeros(self.num_labels)
        gaz_w_gate_init[2 * 1 - 1] = 0.15  # B-address 初始正门控
        gaz_w_gate_init[2 * 1] = 0.15      # I-address 初始正门控
        self.gazetteer_word_gate = nn.Parameter(gaz_w_gate_init)

        # 通道4: GeoNames 地理知识 (knowledge_dim -> 64 -> knowledge_dim)
        geonames_dim = mc.get("ownthink_dim", knowledge_dim)
        self.geonames_encoder = nn.Sequential(
            nn.Linear(geonames_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(mc.get("dropout", 0.1)),
        )
        self.geonames_to_word = nn.Linear(64, knowledge_dim)  # -> 128d 对齐知识编码

        # 通道5: OpenConcepts 实体概念知识 (knowledge_dim -> 64 -> knowledge_dim)
        # 开关关闭时不创建模块，结构与旧 checkpoint 完全一致 (兼容 strict 加载/消融)
        self.openconcepts_enabled = bool(mc.get("openconcepts_enabled", True))
        if self.openconcepts_enabled:
            oc_dim = mc.get("openconcepts_dim", knowledge_dim)
            self.openconcepts_encoder = nn.Sequential(
                nn.Linear(oc_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(mc.get("dropout", 0.1)),
            )
            self.openconcepts_to_word = nn.Linear(64, knowledge_dim)

        # 双通道可学习融合权重 (初始各0.5, 从等权重开始学)
        self.fusion_weight_word = nn.Parameter(torch.tensor(0.0))
        self.fusion_weight_hownet = nn.Parameter(torch.tensor(0.0))
        # 独立门控: 词向量和 HowNet 各学一个逐类型 gate
        # 受益于知识的实体类型初始化为小正值。
        # 注(2026-08-20): 实测 book/game 注入有害，初始正门控改为 0，从零学起
        gate_init = torch.zeros(self.num_labels)
        beneficial_eids = [1, 6, 10]  # address, movie, scene
        for eid in beneficial_eids:
            gate_init[2 * eid - 1] = 0.1  # B-X 初始正门控
            gate_init[2 * eid] = 0.1      # I-X 初始正门控
        self.word_gate = nn.Parameter(gate_init.clone())    # 词向量门控
        self.hownet_gate = nn.Parameter(gate_init.clone())  # HowNet 义原门控
        self.gate_ce_weight = 0.02  # 可被 trainer 退火
        # 门控预测器：预测每个位置的实体类型，用于选择 gate 值
        self.gate_predictor = nn.Linear(hidden_size, self.num_labels)

        # 分层注入: 底层(词向量) + 顶层(HowNet) stream fusion
        self.stream_fusion = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(mc.get("dropout", 0.1)),
        )

        # Scene 边界感知辅助头: 预测每个位置是否为 scene 实体的 start/end
        self.scene_boundary_head = nn.Linear(hidden_size, 2)  # [start_logit, end_logit]

        # BiLSTM 特征编码层（可选）
        self.bilstm_enabled = bool(mc.get("bilstm_enabled", False))
        self.bilstm = None
        classifier_input_size = hidden_size
        if self.bilstm_enabled:
            bilstm_hidden_size = mc.get("bilstm_hidden_size", 256)
            bilstm_num_layers = mc.get("bilstm_num_layers", 1)
            bilstm_dropout = mc.get("bilstm_dropout", 0.2)
            self.bilstm = nn.LSTM(
                input_size=hidden_size,
                hidden_size=bilstm_hidden_size,
                num_layers=bilstm_num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=bilstm_dropout if bilstm_num_layers > 1 else 0.0,
            )
            classifier_input_size = bilstm_hidden_size * 2
            logger.info("BiLSTM 特征编码层已启用: hidden=%d", bilstm_hidden_size)

        # BIO 分类头
        self.classifier = nn.Linear(classifier_input_size, self.num_labels)
        self.crf = CRF(self.num_labels)

        # R-Drop 正则化: 第二次 forward 用额外 dropout 产生不同分布
        rdrop_p = mc.get("rdrop_dropout", 0.3)
        self.rdrop_dropout = nn.Dropout(rdrop_p)

        # Span-level 辅助检测头（针对 address/scene 等长实体）
        self.span_rep = SpanRepresentation(
            hidden_size=hidden_size, span_hidden_dim=256, max_span_length=15)
        self.span_classifier = SpanClassifier(
            span_hidden_dim=256, num_entity_types=10, dropout=mc.get("dropout", 0.1))

        # Tokenizer（逐字级，与数据集 1:1 对齐）
        try:
            tk_path = mc.get("local_model_path", "data/models/bert-base-chinese")
            if os.path.exists(os.path.join(tk_path, "vocab.txt")):
                from src.data.char_tokenizer import CharTokenizer
                self.tokenizer = CharTokenizer.from_model_path(tk_path)
                logger.info("Tokenizer 已加载 (逐字级)")
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    mc.get("encoder_name", "bert-base-chinese"), local_files_only=local_files_only
                )
        except OSError:
            logger.warning("本地未找到 tokenizer，尝试在线下载...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                mc.get("encoder_name", "bert-base-chinese"), local_files_only=False
            )

        self.knowledge = knowledge
        self.ID2ENTITY = NERDataset.ID2ENTITY

    def _build_span_labels(self, labels, attention_mask, span_indices):
        """BIO 标签 -> gold span + 训练 mask（gold span 与 overlap 困难负样本）"""
        B, L = labels.shape
        device = labels.device
        N = len(span_indices)
        span_gold = torch.zeros(B, N, dtype=torch.long, device=device)
        span_train_mask = torch.zeros(B, N, dtype=torch.bool, device=device)

        # 实体类型名 -> ID 映射 (1-indexed, 0=O)
        type_to_id = {name: eid for eid, name in NERDataset.ID2ENTITY.items()}

        for b in range(B):
            seq_len = attention_mask[b].sum().item()
            gold_entities = NERDataset.bio_to_entities(labels[b].cpu(), int(seq_len))
            gold_map = {}
            for start, end, etype in gold_entities:
                tid = type_to_id.get(etype, 0)
                if tid > 0:
                    gold_map[(start, end)] = tid

            for n, (s, e) in enumerate(span_indices):
                if (s, e) in gold_map:
                    span_gold[b, n] = gold_map[(s, e)]
                    span_train_mask[b, n] = True
                else:
                    for gs, ge, _ in gold_entities:
                        if s <= ge and e >= gs:
                            span_train_mask[b, n] = True
                            break

        return span_gold, span_train_mask

    def _apply_gate(self, hidden, gate_logits, gate_params):
        """Apply per-label gating: softmax over predicted types × tanh(gate) per type."""
        gate_weights = torch.softmax(gate_logits, dim=-1)          # [B, L, 21]
        per_pos_gate = (gate_weights * torch.tanh(gate_params)).sum(dim=-1)  # [B, L]
        return per_pos_gate.unsqueeze(-1)  # [B, L, 1]

    def _encode_sequence(self, hidden, attention_mask=None):
        """可选 BiLSTM 编码层。"""
        if self.bilstm is None:
            return hidden

        batch_size, seq_len, _ = hidden.shape
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1).clamp(min=1).cpu()
            packed = torch.nn.utils.rnn.pack_padded_sequence(
                hidden,
                lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_out, _ = self.bilstm(packed)
            encoded, _ = torch.nn.utils.rnn.pad_packed_sequence(
                packed_out,
                batch_first=True,
                total_length=seq_len,
            )
        else:
            encoded, _ = self.bilstm(hidden)
        return encoded

    def forward(self, input_ids, attention_mask=None, knowledge_vecs=None,
                labels=None, use_knowledge=True):
        # BERT 编码 (输出 hidden states 用于分层注入)
        bert_out = self.encoder(
            input_ids, attention_mask,
            output_hidden_states=(use_knowledge and knowledge_vecs is not None),
        )
        if isinstance(bert_out, tuple):
            semantic_hidden, all_hidden = bert_out
        else:
            semantic_hidden = bert_out
            all_hidden = None

        # === 知识增强：独立门控 + 分层注入 ===
        # 底层 (BERT layer 4): 词向量 → 粗粒度词汇知识
        # 顶层 (BERT final): HowNet 义原 → 细粒度语义知识
        fused_hidden = semantic_hidden
        gate_logits = None

        # v4: 输入层注入（knowledge_inject_input=true）——知识投影加到输入嵌入，
        # Transformer 全局自适应，避免中层/顶层残差注入的编码器漂移
        if (use_knowledge and knowledge_vecs is not None
                and isinstance(knowledge_vecs, dict)
                and self.config.get("model", {}).get("knowledge_inject_input", False)):
            emb = self.encoder.embeddings(input_ids)
            bias = torch.zeros_like(emb)

            # 下层通道: 词向量 / Gazetteer / GeoNames / OpenConcepts（任一路可用即注入）
            word_vector_w = self.config.get("model", {}).get("word_vector_weight", 1.0)
            lower_parts = []
            if "word_vector" in knowledge_vecs and knowledge_vecs["word_vector"] is not None:
                lower_parts.append(word_vector_w * self.word_knowledge_encoder(knowledge_vecs["word_vector"]))
            if "gazetteer" in knowledge_vecs and knowledge_vecs["gazetteer"] is not None:
                g_emb = self.gazetteer_embedding(knowledge_vecs["gazetteer"].long())
                gz_w = self.config.get("model", {}).get("gazetteer_weight", 0.1)
                lower_parts.append(gz_w * self.gazetteer_to_word(g_emb))
            if "geonames" in knowledge_vecs and knowledge_vecs["geonames"] is not None:
                geo_h = self.geonames_encoder(knowledge_vecs["geonames"])
                gw = self.config.get("model", {}).get("geonames_weight", 0.1)
                lower_parts.append(gw * self.geonames_to_word(geo_h))
            if (self.openconcepts_enabled
                    and "openconcepts" in knowledge_vecs
                    and knowledge_vecs["openconcepts"] is not None):
                oc_h = self.openconcepts_encoder(knowledge_vecs["openconcepts"])
                ow = self.config.get("model", {}).get("openconcepts_weight", 0.1)
                lower_parts.append(ow * self.openconcepts_to_word(oc_h))
            if lower_parts:
                w_hidden = lower_parts[0]
                for part in lower_parts[1:]:
                    w_hidden = w_hidden + part
                w_proj = self.word_knowledge_to_hidden(w_hidden)
                bias = bias + self._apply_gate(emb, self.gate_predictor(emb), self.word_gate) * w_proj

            if "hownet" in knowledge_vecs and knowledge_vecs["hownet"] is not None:
                h_proj = self.hownet_knowledge_to_hidden(
                    self.hownet_knowledge_encoder(knowledge_vecs["hownet"]))
                bias = bias + self._apply_gate(emb, self.gate_predictor(emb), self.hownet_gate) * h_proj

            if (self.config.get("model", {}).get("gazetteer_word_enabled", True)
                    and "gazetteer_word" in knowledge_vecs
                    and knowledge_vecs["gazetteer_word"] is not None):
                g_proj = self.gazetteer_word_to_hidden(
                    self.gazetteer_word_encoder(knowledge_vecs["gazetteer_word"]))
                bias = bias + self._apply_gate(emb, self.gate_predictor(emb), self.gazetteer_word_gate) * g_proj

            fused_hidden = self.encoder(input_ids, attention_mask, knowledge_bias=bias)
            gate_logits = self.gate_predictor(fused_hidden)

        elif use_knowledge and knowledge_vecs is not None:
            if all_hidden is not None and isinstance(knowledge_vecs, dict):
                # 从 config 读取注入层 (默认 layer 2: hidden_states index = 2+1 = 3)
                inject_layer = self.config.get("model", {}).get("word_inject_layer", 2) + 1
                layer_N = all_hidden[inject_layer]  # embedding + N transformer layers
                streams = []

                # 底层注入: 词向量 / Gazetteer / GeoNames / OpenConcepts（任一路可用即注入）
                word_vector_w = self.config.get("model", {}).get("word_vector_weight", 1.0)
                lower_parts = []
                if "word_vector" in knowledge_vecs and knowledge_vecs["word_vector"] is not None:
                    lower_parts.append(word_vector_w * self.word_knowledge_encoder(knowledge_vecs["word_vector"]))
                if "gazetteer" in knowledge_vecs and knowledge_vecs["gazetteer"] is not None:
                    g_emb = self.gazetteer_embedding(knowledge_vecs["gazetteer"].long())
                    gz_w = self.config.get("model", {}).get("gazetteer_weight", 0.1)
                    lower_parts.append(gz_w * self.gazetteer_to_word(g_emb))
                if "geonames" in knowledge_vecs and knowledge_vecs["geonames"] is not None:
                    geo_h = self.geonames_encoder(knowledge_vecs["geonames"])
                    gw = self.config.get("model", {}).get("geonames_weight", 0.1)
                    lower_parts.append(gw * self.geonames_to_word(geo_h))
                if (self.openconcepts_enabled
                        and "openconcepts" in knowledge_vecs
                        and knowledge_vecs["openconcepts"] is not None):
                    oc_hidden = self.openconcepts_encoder(knowledge_vecs["openconcepts"])
                    ow = self.config.get("model", {}).get("openconcepts_weight", 0.1)
                    lower_parts.append(ow * self.openconcepts_to_word(oc_hidden))

                if lower_parts:
                    w_hidden = lower_parts[0]
                    for part in lower_parts[1:]:
                        w_hidden = w_hidden + part
                    w_proj = self.word_knowledge_to_hidden(w_hidden)  # [B, L, hidden]
                    word_gate_logits = self.gate_predictor(layer_N)
                    word_gate_val = self._apply_gate(layer_N, word_gate_logits, self.word_gate)
                    lower_stream = layer_N + word_gate_val * w_proj
                    streams.append(lower_stream)

                # 顶层注入: HowNet 义原 → BERT final 残差
                upper_stream = semantic_hidden
                if "hownet" in knowledge_vecs and knowledge_vecs["hownet"] is not None:
                    h_hidden = self.hownet_knowledge_encoder(knowledge_vecs["hownet"])
                    h_proj = self.hownet_knowledge_to_hidden(h_hidden)  # [B, L, 768]
                    hownet_gate_logits = self.gate_predictor(semantic_hidden)
                    hownet_gate_val = self._apply_gate(semantic_hidden, hownet_gate_logits, self.hownet_gate)
                    upper_stream = upper_stream + hownet_gate_val * h_proj

                # Gazetteer 地名词向量: 地名库匹配词向量注入顶层
                if self.config.get("model", {}).get("gazetteer_word_enabled", True) and \
                   "gazetteer_word" in knowledge_vecs and knowledge_vecs["gazetteer_word"] is not None:
                    gzw_hidden = self.gazetteer_word_encoder(knowledge_vecs["gazetteer_word"])
                    gzw_proj = self.gazetteer_word_to_hidden(gzw_hidden)  # [B, L, 768]
                    gzw_gate_logits = self.gate_predictor(semantic_hidden) if gate_logits is None else gate_logits
                    gzw_gate_val = self._apply_gate(semantic_hidden, gzw_gate_logits, self.gazetteer_word_gate)
                    upper_stream = upper_stream + gzw_gate_val * gzw_proj

                streams.append(upper_stream)

                if len(streams) == 2:
                    # 双通道: 拼接底层和顶层表示 → 融合投影
                    fused_hidden = self.stream_fusion(torch.cat(streams, dim=-1))
                elif len(streams) == 1:
                    fused_hidden = streams[0]

                # Gate CE 监督：用 fused features 预测实体类型
                gate_logits = self.gate_predictor(fused_hidden)
            else:
                # 向后兼容：单知识源 tensor
                k_hidden = self.word_knowledge_encoder(knowledge_vecs)
                k_proj = self.word_knowledge_to_hidden(k_hidden)
                gate_logits = self.gate_predictor(semantic_hidden)
                gate_val = self._apply_gate(semantic_hidden, gate_logits, self.word_gate)
                fused_hidden = semantic_hidden + gate_val * k_proj

        # 可选 BiLSTM 特征编码 → Linear → CRF
        encoded_hidden = self._encode_sequence(fused_hidden, attention_mask)
        emissions = self.classifier(encoded_hidden)
        mask = attention_mask.bool() if attention_mask is not None else None

        loss = None
        predictions = None

        gate_ce_loss = None
        span_loss = None
        scene_boundary_loss = None
        if labels is not None:
            # CRF._forward 内部已做 per-token 归一化（logZ-score 求和后除以总 token 数），
            # 此处不再二次除以 n_tokens（修复双重归一化，保持与辅助 loss 的尺度语义一致）
            loss = self.crf(emissions, labels, mask)

            # gate_predictor 直接监督：用 gold labels 训练实体类型识别
            if gate_logits is not None:
                gate_ce_loss = torch.nn.functional.cross_entropy(
                    gate_logits[mask].view(-1, self.num_labels),
                    labels[mask].view(-1),
                    reduction="mean",
                )
                loss = loss + self.gate_ce_weight * gate_ce_loss

            # 弱实体类型辅助 loss（仅知识增强模式下启用）
            # scene/address/book/movie 在词向量方案下表现较弱，通过加权 CE 提供额外梯度信号
            if self.knowledge is not None:
                label_weights = torch.ones(self.num_labels, device=emissions.device)
                for eid, w in self._TYPE_WEIGHTS.items():
                    label_weights[2 * eid - 1] = w  # B-X
                    label_weights[2 * eid] = w       # I-X

                model_cfg = self.config.get("model", {})
                aux_loss = torch.nn.functional.cross_entropy(
                    emissions[mask].view(-1, self.num_labels),
                    labels[mask].view(-1),
                    weight=label_weights,
                    label_smoothing=model_cfg.get("label_smoothing", 0.05),
                    reduction="mean",
                )
                aux_w = model_cfg.get("aux_loss_weight", 0.05)
                loss = loss + aux_w * aux_loss

            # Span-level 辅助检测（按长度加权: 长实体 address/scene 权重更高）
            span_indices, span_reprs, span_valid = self.span_rep(fused_hidden, attention_mask)
            span_logits = self.span_classifier(span_reprs)  # [B, N, 11]
            span_gold, span_train_mask = self._build_span_labels(labels, attention_mask, span_indices)

            train_span_mask = span_valid & span_train_mask
            if train_span_mask.sum() > 0:
                B = labels.shape[0]
                # 按 span 长度计算权重: len/4, 上限 3.0
                span_lengths = torch.tensor(
                    [end - start + 1 for start, end in span_indices],
                    dtype=torch.float, device=span_logits.device
                ).unsqueeze(0).expand(B, -1)  # [B, total_spans]
                per_span_weight = (span_lengths / 4.0).clamp(max=3.0)  # 1字→0.25, 4字→1.0, 12+字→3.0

                ce = torch.nn.functional.cross_entropy(
                    span_logits[train_span_mask],
                    span_gold[train_span_mask],
                    reduction="none",
                )
                weights = per_span_weight[train_span_mask]
                span_loss = (ce * weights).sum() / weights.sum().clamp(min=1.0)

                model_cfg = self.config.get("model", {})
                span_w = model_cfg.get("span_loss_weight", 0.03)
                loss = loss + span_w * span_loss

            # === Scene 边界感知辅助 loss ===
            # 预测每个 token 是否为 scene 实体的 start/end 边界
            scene_boundary_w = self.config.get("model", {}).get("scene_boundary_loss_weight", 0.0)
            if scene_boundary_w > 0:
                boundary_logits = self.scene_boundary_head(fused_hidden)  # [B, L, 2]
                boundary_labels = self._build_scene_boundary_labels(labels, attention_mask)
                scene_b_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    boundary_logits[mask], boundary_labels[mask], reduction="mean"
                )
                scene_boundary_loss = scene_b_loss
                loss = loss + scene_boundary_w * scene_b_loss

            # === R-Drop 正则化: KL 散度约束两次 dropout 输出一致性 ===
            rdrop_w = self.config.get("model", {}).get("rdrop_weight", 0.3)
            if rdrop_w > 0 and self.training:
                emissions2 = self.classifier(self.rdrop_dropout(encoded_hidden))
                p1 = torch.log_softmax(emissions, dim=-1)
                p2 = torch.softmax(emissions2, dim=-1)
                kl_12 = torch.nn.functional.kl_div(p1[mask], p2[mask], reduction="batchmean")
                p1_r = torch.log_softmax(emissions2, dim=-1)
                p2_r = torch.softmax(emissions, dim=-1)
                kl_21 = torch.nn.functional.kl_div(p1_r[mask], p2_r[mask], reduction="batchmean")
                loss = loss + rdrop_w * (kl_12 + kl_21) / 2

        predictions = self.crf.decode(emissions, mask)

        return {
            "loss": loss,
            "predictions": predictions,
            "emissions": emissions,
            "hidden_states": fused_hidden,
            "gate_ce_loss": gate_ce_loss,
            "span_loss": span_loss if labels is not None else None,
            "scene_boundary_loss": scene_boundary_loss,
        }

    def _build_scene_boundary_labels(self, labels, attention_mask):
        """Build scene entity boundary labels from BIO tags.
        Returns: boundary_labels [B, L, 2] where [:,0]=start, [:,1]=end
        Scene type ID = 10.
        """
        B, L = labels.shape
        boundary_labels = torch.zeros(B, L, 2, device=labels.device)
        scene_b_tag = 2 * 10 - 1  # B-scene = 19
        scene_i_tag = 2 * 10      # I-scene = 20

        for b in range(B):
            seq_len = attention_mask[b].sum().long().item()
            for pos in range(1, seq_len - 1):  # skip [CLS] and [SEP]
                tag = labels[b, pos].item()
                if tag == scene_b_tag:
                    boundary_labels[b, pos, 0] = 1.0  # start boundary
                elif tag == scene_i_tag:
                    next_tag = labels[b, pos + 1].item()
                    if next_tag != scene_i_tag:  # end of scene entity
                        boundary_labels[b, pos, 1] = 1.0  # end boundary

        return boundary_labels

    def predict(self, text, max_seq_length=128, use_knowledge=True):
        self.eval()
        encoding = self.tokenizer(
            text, max_length=max_seq_length, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        device = next(self.parameters()).device
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        model_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_knowledge": use_knowledge,
        }

        if use_knowledge and self.knowledge is not None and self.knowledge.is_built():
            k_vecs = self.knowledge.get_knowledge_vectors(text, max_seq_length)
            model_kwargs["knowledge_vecs"] = torch.tensor([k_vecs], dtype=torch.float)

        with torch.no_grad():
            outputs = self.forward(**model_kwargs)

        predictions = outputs["predictions"][0]
        seq_len = attention_mask.sum().item()

        # CRF 实体
        crf_entities = NERDataset.bio_to_entities(predictions, seq_len)
        crf_set = {(s, e, t) for s, e, t in crf_entities if t != "O"}

        # Span 辅助检测：高置信度 span 预测作为补充
        span_entities = set()
        fused_hidden = outputs.get("hidden_states")
        if fused_hidden is not None:
            span_indices, span_reprs, span_valid = self.span_rep(fused_hidden, attention_mask)
            span_logits = self.span_classifier(span_reprs)  # [1, N, 11]
            span_probs = torch.softmax(span_logits[0], dim=-1)  # [N, 11]
            best_types = span_probs.argmax(dim=-1)  # [N]
            best_scores = span_probs.max(dim=-1).values  # [N]

            for n, (s, e) in enumerate(span_indices):
                if not span_valid[0, n]:
                    continue
                tid = best_types[n].item()
                score = best_scores[n].item()
                if tid > 0 and score > 0.7:  # 高置信度非 O 预测
                    etype = self.ID2ENTITY.get(tid, "O")
                    if etype != "O":
                        span_entities.add((s, e, etype))

        # 合并：CRF 优先，span 补充不重叠的实体
        def overlap(a, b):
            return max(a[0], b[0]) <= min(a[1], b[1])

        merged = set(crf_set)
        for se in span_entities:
            if not any(overlap(se, ce) for ce in crf_set):
                merged.add(se)

        merged = set(postprocess_address_entities(text, list(merged), self.ID2ENTITY))
        merged = set(postprocess_scene_entities(text, list(merged), self.ID2ENTITY))

        decoded = []
        for start, end, etype in merged:
            char_start = max(0, start - 1)
            char_end = min(len(text) - 1, end - 1)
            if char_start <= char_end:
                decoded.append({
                    "text": text[char_start:char_end + 1],
                    "type": etype,
                    "start": char_start,
                    "end": char_end,
                    "score": 1.0,
                })
        return decoded
