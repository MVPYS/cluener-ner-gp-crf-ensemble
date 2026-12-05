# -*- coding: utf-8 -*-
"""逐字级 Tokenizer（对齐官方 CLUEbenchmark CNerTokenizer）

背景：中文 RoBERTa 的 HF 分词器会把连续英文字母/数字合并成子词
（如 "vs"、"NBALive"），破坏"字符位置 == token 位置"的对齐假设，
导致含英文实体的样本标签整体错位（CLUENER2020 约 3.9% 实体受损）。
官方 baseline 强制逐字 tokenize 规避了该问题。本类复刻其行为：
  每个字符一个 token（词表外字符 -> [UNK]），保证 1:1 对齐。
"""
import os

import torch


class CharTokenizer:
    def __init__(self, vocab_file, do_lower_case=False,
                 unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]", pad_token="[PAD]"):
        self.do_lower_case = do_lower_case
        self.vocab = {}
        self.ids_to_tokens = {}
        with open(vocab_file, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                token = line.rstrip("\n")
                self.vocab[token] = i
                self.ids_to_tokens[i] = token
        self.unk_id = self.vocab.get(unk_token, 100)
        self.cls_id = self.vocab.get(cls_token, 101)
        self.sep_id = self.vocab.get(sep_token, 102)
        self.pad_id = self.vocab.get(pad_token, 0)

    @classmethod
    def from_model_path(cls, model_dir, do_lower_case=False):
        return cls(os.path.join(model_dir, "vocab.txt"), do_lower_case=do_lower_case)

    def tokenize(self, text):
        tokens = []
        for c in text:
            if self.do_lower_case:
                c = c.lower()
            tokens.append(c if c in self.vocab else "[UNK]")
        return tokens

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab.get(t, self.unk_id) for t in tokens]

    def __call__(self, text, max_length=128, padding="max_length",
                 truncation=True, return_tensors=None, **kwargs):
        """与 HF tokenizer 调用接口对齐（NERDataset 直接调用）"""
        if isinstance(text, str):
            texts = [text]
        else:
            texts = list(text)
        batch_input_ids, batch_mask = [], []
        for t in texts:
            ids = [self.cls_id] + self.convert_tokens_to_ids(self.tokenize(t)) + [self.sep_id]
            if truncation and len(ids) > max_length:
                ids = ids[:max_length]
            mask = [1] * len(ids)
            if padding == "max_length":
                pad_len = max_length - len(ids)
                ids = ids + [self.pad_id] * pad_len
                mask = mask + [0] * pad_len
            batch_input_ids.append(ids)
            batch_mask.append(mask)
        input_ids = torch.tensor(batch_input_ids, dtype=torch.long)
        attention_mask = torch.tensor(batch_mask, dtype=torch.long)
        if return_tensors != "pt":
            input_ids = input_ids.tolist()
            attention_mask = attention_mask.tolist()
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def __len__(self):
        return len(self.vocab)
