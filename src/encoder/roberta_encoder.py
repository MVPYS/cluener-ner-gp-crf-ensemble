"""RoBERTa 编码层

当前项目默认加载 data/models/chinese-roberta-wwm-ext。
"""
import logging
import os

import torch
import torch.nn as nn
from transformers import AutoModel

logger = logging.getLogger(__name__)


class RoBERTaEncoder(nn.Module):
    """RoBERTa 编码器。"""

    def __init__(
        self,
        model_name="chinese-roberta-wwm-ext",
        dropout=0.1,
        local_files_only=True,
    ):
        super().__init__()
        self.model_name = model_name
        self.hidden_size = 768

        local_path = os.environ.get(
            "LOCAL_MODEL_PATH", "data/models/chinese-roberta-wwm-ext"
        )

        if os.path.exists(
            os.path.join(local_path, "pytorch_model.bin")
        ) or os.path.exists(os.path.join(local_path, "model.safetensors")):
            try:
                self.backbone = AutoModel.from_pretrained(
                    local_path,
                    local_files_only=True,
                )
                logger.info("RoBERTa 模型已加载 (本地路径): %s", local_path)
                self.hidden_size = self.backbone.config.hidden_size
                self.dropout = nn.Dropout(dropout)
                self._enable_gradient_checkpointing()
                return
            except Exception as exc:
                logger.warning("加载本地路径失败: %s", exc)

        try:
            self.backbone = AutoModel.from_pretrained(
                model_name,
                local_files_only=local_files_only,
            )
            logger.info(
                "RoBERTa 模型已加载 (HuggingFace 缓存): %s", model_name
            )
        except OSError:
            if not local_files_only:
                raise
            logger.warning("本地未找到 %s，尝试在线下载...", model_name)
            try:
                self.backbone = AutoModel.from_pretrained(
                    model_name,
                    local_files_only=False,
                )
                logger.info("RoBERTa 模型已加载 (在线下载): %s", model_name)
            except Exception as exc:
                raise OSError(
                    f"无法加载模型 {model_name}。请运行以下命令下载:\n"
                    "  python scripts/prepare_local_model.py\n"
                    "或将 cache 中的模型文件补全。"
                ) from exc

        self.hidden_size = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self._enable_gradient_checkpointing()

    def _enable_gradient_checkpointing(self):
        if self.backbone.supports_gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable()
            logger.info("梯度检查点已启用")

    def forward(
        self,
        input_ids,
        attention_mask=None,
        token_type_ids=None,
        output_hidden_states=False,
        knowledge_bias=None,
    ):
        if knowledge_bias is not None:
            # 输入层知识注入路径：embeddings + bias → encoder（知识作为输入特征，
            # Transformer 全局自适应，避免中层残差注入造成的编码器漂移）
            embeddings = self.backbone.embeddings(input_ids)
            embeddings = embeddings + knowledge_bias
            outputs = self.backbone(
                inputs_embeds=embeddings,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                return_dict=True,
            )
            return self.dropout(outputs.last_hidden_state)

        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
            output_hidden_states=output_hidden_states,
        )
        sequence_output = self.dropout(outputs.last_hidden_state)
        if output_hidden_states:
            return sequence_output, outputs.hidden_states
        return sequence_output

    def embeddings(self, input_ids):
        """返回输入 token 的 embedding（未过 Transformer 层）"""
        return self.backbone.embeddings(input_ids)

    def freeze_encoder(self, freeze=True):
        for param in self.backbone.parameters():
            param.requires_grad = not freeze

    def unfreeze_layers(self, num_last_layers=4):
        self.freeze_encoder(True)
        layers = self.backbone.encoder.layer
        for layer in layers[-num_last_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
        for param in self.backbone.pooler.parameters():
            param.requires_grad = True

    def get_hidden_size(self):
        return self.hidden_size

    def get_output_dim(self):
        return self.hidden_size
