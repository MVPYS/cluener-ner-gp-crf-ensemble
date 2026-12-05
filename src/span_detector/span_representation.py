"""
Span 表示模块（向量化版本）
为每个候选 span 构建特征表示: [h_i; h_j; width_emb]
向量化实现：按宽度分组，O(max_span) 次迭代代替 O(L²) 双重循环
"""
import torch
import torch.nn as nn


class SpanRepresentation(nn.Module):
    def __init__(self, hidden_size=768, span_hidden_dim=256, max_span_length=15):
        super().__init__()
        self.max_span_length = max_span_length
        self.span_hidden_dim = span_hidden_dim
        self.width_embedding = nn.Embedding(max_span_length + 1, span_hidden_dim)
        self.span_projection = nn.Sequential(
            nn.Linear(hidden_size * 2 + span_hidden_dim, span_hidden_dim),
            nn.LayerNorm(span_hidden_dim),
            nn.GELU(),
        )

    def forward(self, sequence_hidden, attention_mask=None):
        """向量化 span 枚举
        Args:
            sequence_hidden: [B, L, hidden_size]
            attention_mask: [B, L] 有效位置 mask
        Returns:
            span_indices: List[(start, end)]  所有候选 span
            span_reprs:   [B, total_spans, span_hidden_dim]
            valid_mask:   [B, total_spans] 有效 span mask
        """
        B, L, D = sequence_hidden.shape
        max_w = min(self.max_span_length, L)
        device = sequence_hidden.device

        span_list = []
        valid_list = []
        span_indices = []

        for w in range(1, max_w + 1):
            n_spans = L - w
            if n_spans <= 0:
                break

            # 向量化 gather: 所有同宽度 span 并行处理
            starts = sequence_hidden[:, :n_spans, :]    # [B, n_spans, D]
            ends = sequence_hidden[:, w:, :]             # [B, n_spans, D]

            # 宽度编码
            width_idx = torch.full((B, n_spans), w, dtype=torch.long, device=device)
            width_emb = self.width_embedding(width_idx)  # [B, n_spans, span_dim]

            # 拼接 → 投影
            span_repr = torch.cat([starts, ends, width_emb], dim=-1)
            span_repr = self.span_projection(span_repr)  # [B, n_spans, span_dim]
            span_list.append(span_repr)

            # 有效性 mask
            if attention_mask is not None:
                start_valid = attention_mask[:, :n_spans].bool()
                end_valid = attention_mask[:, w:].bool()
                span_valid = start_valid & end_valid
            else:
                span_valid = torch.ones(B, n_spans, dtype=torch.bool, device=device)
            valid_list.append(span_valid)

            # 记录 span 索引
            for i in range(n_spans):
                span_indices.append((i, i + w))

        if not span_list:
            dummy = torch.zeros(B, 1, self.span_hidden_dim, device=device)
            return [(0, 0)], dummy, torch.ones(B, 1, dtype=torch.bool, device=device)

        span_reprs = torch.cat(span_list, dim=1)       # [B, total, span_dim]
        valid_mask = torch.cat(valid_list, dim=1)       # [B, total]
        return span_indices, span_reprs, valid_mask

    def get_output_dim(self):
        return self.span_hidden_dim
