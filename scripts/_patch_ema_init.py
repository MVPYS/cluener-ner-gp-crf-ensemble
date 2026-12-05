# -*- coding: utf-8 -*-
"""修正 EMA：激活时以当前权重初始化影子参数（原来用随机初始化权重累计）"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "src", "training", "gp_trainer.py")
t = open(P, encoding="utf-8").read()

old = '''                    if self.ema is not None and self.best_f1 >= self.ema_start_f1:
                        self._ema_active = True
                        self.ema.update(self.model)'''

new = '''                    if self.ema is not None and self.best_f1 >= self.ema_start_f1:
                        if not self._ema_active:
                            # 关键：以当前（已训练）权重初始化 EMA 影子参数，
                            # 否则 0.999 衰减下影子长期停留在随机初始化附近
                            self._ema_active = True
                            self.ema = EMA(self.model, self.ema_decay)
                            logger.info("EMA 激活（以当前权重初始化），decay=%.4f", self.ema_decay)
                        else:
                            self.ema.update(self.model)'''

assert old in t
t = t.replace(old, new)
open(P, "w", encoding="utf-8").write(t)
print("patched")
