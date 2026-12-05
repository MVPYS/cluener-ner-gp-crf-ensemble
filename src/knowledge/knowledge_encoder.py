"""知识编码器（简化版）
输入：知识向量 [B, L, input_dim]
输出：投影到 knowledge_dim 的知识向量 [B, L, knowledge_dim]
"""
import torch
import torch.nn as nn


class KnowledgeEncoder(nn.Module):
    """轻量级知识投影层：知识向量 → 统一 knowledge_dim

    支持多种知识源：
    - 词向量: input_dim=200 或 300
    两层渐进投影以保留更多信息。
    """

    def __init__(self, input_dim=64, knowledge_dim=128, dropout=0.1):
        super().__init__()
        self.knowledge_dim = knowledge_dim
        self.input_dim = input_dim
        hidden_dim = max(input_dim // 2, knowledge_dim)
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, knowledge_dim),
            nn.LayerNorm(knowledge_dim),
            nn.Dropout(dropout),
            nn.GELU(),
        )

    def forward(self, knowledge_vecs):
        # knowledge_vecs: [B, L, input_dim]
        return self.proj(knowledge_vecs)  # [B, L, knowledge_dim]

    def get_output_dim(self):
        return self.knowledge_dim
