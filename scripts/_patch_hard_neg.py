# -*- coding: utf-8 -*-
"""硬负例辅助 BCE：
1) NERDataset 透传 idx；collate 堆叠
2) GPTrainer 读取 hard_negatives JSON，在 loss 中加 span 级 BCE（目标 0）
"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------- dataset
p_ds = os.path.join(BASE, "src", "data", "dataset.py")
t = open(p_ds, encoding="utf-8").read()

old = '''        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "text": text,
        }'''
new = '''        result = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "text": text,
            "idx": torch.tensor(idx, dtype=torch.long),
        }'''
assert old in t, "dataset item pattern missing"
t = t.replace(old, new, 1)

# collate: 在 return result 之前加 idx 堆叠
old_ret = '''        return result

    @staticmethod
    def bio_to_entities(labels, attention_len):'''
new_ret = '''        if "idx" in batch[0]:
            result["idx"] = torch.stack([b["idx"] for b in batch])
        return result

    @staticmethod
    def bio_to_entities(labels, attention_len):'''
assert old_ret in t, "collate return pattern missing"
t = t.replace(old_ret, new_ret, 1)
open(p_ds, "w", encoding="utf-8").write(t)
print("dataset patched")

# ---------------- trainer
p_tr = os.path.join(BASE, "src", "training", "gp_trainer.py")
t = open(p_tr, encoding="utf-8").read()

old_init = '''        self.fgm = FGM(self.model, self.fgm_eps) if self.fgm_eps > 0 else None'''
new_init = '''        self.hard_neg_w = float(self.tc.get("hard_neg_weight", 0.0))
        self.hard_negs = {}
        hn_path = self.tc.get("hard_negatives_path", "")
        if self.hard_neg_w > 0 and hn_path:
            import json as _json
            full = hn_path if os.path.isabs(hn_path) else os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), hn_path)
            self.hard_negs = {int(k): v for k, v in _json.load(open(full, encoding="utf-8"))["negatives"].items()}
            logger.info("硬负例已加载: %d 条样本, 权重=%.3f", len(self.hard_negs), self.hard_neg_w)
        self.fgm = FGM(self.model, self.fgm_eps) if self.fgm_eps > 0 else None'''
assert old_init in t
t = t.replace(old_init, new_init, 1)

old_sig = '''    def _loss_with_recipe(self, kwargs, epoch, attention_mask):'''
new_sig = '''    def _loss_with_recipe(self, kwargs, epoch, attention_mask, batch_idx=None):'''
assert old_sig in t
t = t.replace(old_sig, new_sig, 1)

old_tail = '''        return total, tc_losses'''
new_tail = '''        # 硬负例辅助 BCE：对该类"高共识但 gold 缺失"的 span 显式压低
        if self.hard_neg_w > 0 and self.hard_negs and batch_idx is not None and scores is not None:
            import torch.nn.functional as _F
            bc = 0
            n_neg = 0
            for b, sidx in enumerate(batch_idx):
                for (s0, e0, tname) in self.hard_negs.get(int(sidx), []):
                    c = self.model.ENT2ID.get(tname) if hasattr(self.model, "ENT2ID") else None
                    if c is None:
                        continue
                    i, j = int(s0) + 1, int(e0) + 1
                    if i >= scores.size(2) or j >= scores.size(3):
                        continue
                    logit = scores[b, c, i, j]
                    bc = bc + _F.binary_cross_entropy_with_logits(
                        logit.unsqueeze(0), torch.zeros(1, device=logit.device, dtype=logit.dtype))
                    n_neg += 1
            if n_neg:
                total = total + self.hard_neg_w * (bc / n_neg)
        return total, tc_losses'''
assert old_tail in t
t = t.replace(old_tail, new_tail, 1)

old_call = '''                        total, _ = self._loss_with_recipe(kwargs, epoch, attention_mask)'''
new_call = '''                        total, _ = self._loss_with_recipe(kwargs, epoch, attention_mask,
                                                          batch.get("idx"))'''
assert old_call in t
t = t.replace(old_call, new_call, 1)
old_call2 = '''                    total, _ = self._loss_with_recipe(kwargs, epoch, attention_mask)
                    (total / accumulation).backward()'''
new_call2 = '''                    total, _ = self._loss_with_recipe(kwargs, epoch, attention_mask,
                                                      batch.get("idx"))
                    (total / accumulation).backward()'''
assert old_call2 in t
t = t.replace(old_call2, new_call2, 1)
open(p_tr, "w", encoding="utf-8").write(t)
print("trainer patched")
