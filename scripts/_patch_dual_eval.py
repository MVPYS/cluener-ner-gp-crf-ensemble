# -*- coding: utf-8 -*-
"""改为 raw/EMA 双评估取优；保存对应权重；EMA 衰减放缓"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "src", "training", "gp_trainer.py")
t = open(P, encoding="utf-8").read()

# 1) 双评估：raw 与 EMA 各测一次，取较优，并记录模式
old_eval = '''    def _evaluate(self, eval_dataset, threshold):
        from src.training.gp_evaluator import evaluate_gp
        use_ema = self.ema is not None and self._ema_active
        if use_ema:
            self.ema.apply(self.model)
        results = evaluate_gp(self.model, eval_dataset, self.config, threshold=threshold)
        if use_ema:
            self.ema.restore(self.model)
        self.model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return results.get("strict", {}).get("f1", 0.0)'''

new_eval = '''    def _evaluate(self, eval_dataset, threshold):
        """同时评估 raw 与 EMA（若已激活），取较优者；结果写入 self._eval_mode"""
        from src.training.gp_evaluator import evaluate_gp
        raw = evaluate_gp(self.model, eval_dataset, self.config, threshold=threshold)
        raw_f1 = raw.get("strict", {}).get("f1", 0.0)
        best_f1, mode = raw_f1, "raw"
        if self.ema is not None and self._ema_active:
            self.ema.apply(self.model)
            ema = evaluate_gp(self.model, eval_dataset, self.config, threshold=threshold)
            ema_f1 = ema.get("strict", {}).get("f1", 0.0)
            self.ema.restore(self.model)
            if ema_f1 > raw_f1:
                best_f1, mode = ema_f1, "ema"
        self._eval_mode = mode
        self.model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return best_f1'''

assert old_eval in t
t = t.replace(old_eval, new_eval)

# 2) 保存时按 _eval_mode 决定是否用 EMA 权重
old_save = '''        state = self.model.state_dict()
        if is_best and self.ema is not None and self._ema_active:
            self.ema.apply(self.model)
            state = self.model.state_dict()
            self.ema.restore(self.model)'''
new_save = '''        state = self.model.state_dict()
        use_ema = bool(is_best and self.ema is not None and self._ema_active
                       and getattr(self, "_eval_mode", "raw") == "ema")
        if use_ema:
            self.ema.apply(self.model)
            state = self.model.state_dict()
            self.ema.restore(self.model)'''
assert old_save in t
t = t.replace(old_save, new_save)

t = t.replace('''                "ema": bool(is_best and self.ema is not None and self._ema_active),''',
              '''                "ema": use_ema,''')
t = t.replace('''        logger.info("模型已保存: %s%s", path, " (EMA)" if (is_best and self._ema_active) else "")''',
              '''        logger.info("模型已保存: %s%s", path, " (EMA)" if use_ema else "")''')

# 3) 初始化 _eval_mode
t = t.replace('''        self._ema_active = False''', '''        self._ema_active = False
        self._eval_mode = "raw"''')

open(P, "w", encoding="utf-8").write(t)
print("patched")
