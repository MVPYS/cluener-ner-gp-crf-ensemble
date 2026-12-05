# -*- coding: utf-8 -*-
"""修正 checkpoint 保存：EMA 模式下必须 clone 张量，否则 restore 后 state_dict 指的是 raw 权重"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "src", "training", "gp_trainer.py")
t = open(P, encoding="utf-8").read()

old = '''        state = self.model.state_dict()
        use_ema = bool(is_best and self.ema is not None and self._ema_active
                       and getattr(self, "_eval_mode", "raw") == "ema")
        if use_ema:
            self.ema.apply(self.model)
            state = self.model.state_dict()
            self.ema.restore(self.model)'''
new = '''        use_ema = bool(is_best and self.ema is not None and self._ema_active
                       and getattr(self, "_eval_mode", "raw") == "ema")
        if use_ema:
            self.ema.apply(self.model)
            state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.ema.restore(self.model)
        else:
            state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}'''

assert old in t
t = t.replace(old, new)
open(P, "w", encoding="utf-8").write(t)
print("patched")
