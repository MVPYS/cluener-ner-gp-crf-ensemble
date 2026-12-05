"""
Span 分类器
对每个候选 Span 进行实体类型分类
输出：11 类（O + 10 种 CLUENER2020 实体类型）
"""
import torch
import torch.nn as nn


class SpanClassifier(nn.Module):
    def __init__(self, span_hidden_dim=256, num_entity_types=10, dropout=0.1):
        super().__init__()
        self.num_types = num_entity_types + 1  # +1 for O (not an entity)
        self.classifier = nn.Sequential(
            nn.Linear(span_hidden_dim, span_hidden_dim),
            nn.LayerNorm(span_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(span_hidden_dim, self.num_types),
        )

    def forward(self, span_representations):
        """span_representations: [B, N, span_dim] → [B, N, num_types]"""
        return self.classifier(span_representations)
