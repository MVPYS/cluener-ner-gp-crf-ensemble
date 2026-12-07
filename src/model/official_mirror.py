# -*- coding: utf-8 -*-
"""官方 tf_version RoBERTa-wwm-large-ext 基线 1:1 镜像

对照 run_classifier_roberta_wwm_large.py 逐行核对：
- 特征: concat(第12层输出, 第24层输出) -> 2048 维（get_all_encoder_layers[11] 与 [-1]）
- 标签: BMES 41（['O'] + B/M/E/S × 10 类，顺序与官方 get_labels 一致）
- 损失: 无结构约束 CRF NLL（tf.contrib.crf 无 BIO 硬约束）
- 解码: 逐 token argmax（官方 predict 用 argmax，非 Viterbi）+ 官方 get_result 的宽松 BMES 解析
- dropout 0.1 作用于融合输出；输出层 truncated_normal(0.02) 初始化、bias 零
"""
import torch
import torch.nn as nn
from transformers import AutoModel

TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]
BMES_LABELS = ["O"] + [f"{p}-{t}" for p in ("B", "M", "E", "S") for t in TYPES]
LABEL2ID = {l: i for i, l in enumerate(BMES_LABELS)}
NUM_LABELS = 41


def spans_to_bmes(text_len, spans):
    tags = ["O"] * text_len
    for s, e, t in spans:
        if s < 0 or e >= text_len or s > e or t not in TYPES:
            continue
        if s == e:
            tags[s] = f"S-{t}"
        else:
            tags[s] = f"B-{t}"
            tags[e] = f"E-{t}"
            for p in range(s + 1, e):
                tags[p] = f"M-{t}"
    return tags


def bmes_to_spans(tags):
    """官方 get_result 的逐行等价实现（含对孤儿 M/E 的宽松处理）"""
    spans = []
    temp_word = []
    temp_pos = ""
    for i, label in enumerate(tags):
        if label.startswith("O"):
            if temp_word:
                spans.append((min(temp_word), max(temp_word), temp_pos))
            temp_word, temp_pos = [], ""
        elif label.startswith("S-"):
            if temp_word:
                spans.append((min(temp_word), max(temp_word), temp_pos))
            spans.append((i, i, label.split("-")[1]))
            temp_word, temp_pos = [], ""
        elif label.startswith("B-"):
            if temp_word:
                spans.append((min(temp_word), max(temp_word), temp_pos))
            temp_word = [i]
            temp_pos = label.split("-")[1]
        elif label.startswith("M-"):
            if temp_word:
                temp_word.append(i)
                if temp_pos == "":
                    temp_pos = label.split("-")[1]
        else:  # E- 及其它：官方 else 分支
            if temp_word:
                temp_word.append(i)
                if temp_pos == "":
                    temp_pos = label.split("-")[1]
                spans.append((min(temp_word), max(temp_word), temp_pos))
            temp_word, temp_pos = [], ""
    return spans


class PlainCRF(nn.Module):
    """无结构约束 CRF（tf.contrib.crf 等价）：仅 NLL，解码用 argmax"""

    def __init__(self, num_tags):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags) * 0.1)
        self.start_transitions = nn.Parameter(torch.zeros(num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(num_tags))

    def forward(self, emissions, tags, mask):
        # emissions [B,L,T], tags [B,L], mask [B,L] (bool)
        B, L, T = emissions.shape
        mask = mask.bool()
        # 分子：gold 路径分数
        score = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, 0:1]).squeeze(1)
        for i in range(1, L):
            trans = self.transitions[tags[:, i - 1], tags[:, i]]
            emit = emissions[:, i].gather(1, tags[:, i:i + 1]).squeeze(1)
            score = score + (trans + emit) * mask[:, i]
        score = score + self.end_transitions[tags[:, -1]]
        # 分母：前向算法
        alpha = self.start_transitions + emissions[:, 0]
        for i in range(1, L):
            nxt = alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, i].unsqueeze(1)
            nxt = torch.logsumexp(nxt, dim=1)
            alpha = torch.where(mask[:, i].unsqueeze(1), nxt, alpha)
        logZ = torch.logsumexp(alpha + self.end_transitions, dim=1)
        return (logZ - score).mean()


class OfficialMirrorModel(nn.Module):
    def __init__(self, model_path, gradient_checkpointing=True):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_path)
        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable()
        h = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(2 * h, NUM_LABELS)
        nn.init.trunc_normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)
        self.crf = PlainCRF(NUM_LABELS)

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.backbone(input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hs = out.hidden_states  # hs[0]=emb, hs[k]=第k层输出
        fused = torch.cat([hs[12], hs[24]], dim=-1)  # 第12层 + 第24层
        fused = self.dropout(fused)
        logits = self.classifier(fused)
        loss = None
        if labels is not None:
            loss = self.crf(logits, labels, attention_mask)
        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def predict_spans(self, input_ids, attention_mask, text_len):
        logits = self.forward(input_ids, attention_mask)["logits"]
        # 官方: probabilities[1:-1] 后 argmax；get_result 只读 min(len(sentence), len(label))
        tags_ids = logits[0, 1:1 + text_len].argmax(dim=-1).tolist()
        tags = [BMES_LABELS[i] for i in tags_ids]
        return bmes_to_spans(tags)