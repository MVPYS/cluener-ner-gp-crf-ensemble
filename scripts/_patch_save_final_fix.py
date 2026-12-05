# -*- coding: utf-8 -*-
"""修正 save_final 的 NameError：用 self.tc 取 output_dir，并补目录创建"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "src", "training", "trainer.py")
t = open(P, encoding="utf-8").read()

old = '''        if self.tc.get("save_final", False):
            torch.save(
                {
                    "model_state_dict": {k: v.detach().clone()
                                         for k, v in self.model.state_dict().items()},
                    "config": self.config,
                    "best_f1": self.best_f1,
                    "epochs_done": self.tc.get("num_epochs", 0),
                },
                os.path.join(output_dir, "final_model.pt"),
            )
            logger.info("最终 checkpoint 已保存: %s", os.path.join(output_dir, "final_model.pt"))'''

new = '''        if self.tc.get("save_final", False):
            final_dir = self.tc.get("output_dir", "outputs")
            os.makedirs(final_dir, exist_ok=True)
            final_path = os.path.join(final_dir, "final_model.pt")
            torch.save(
                {
                    "model_state_dict": {k: v.detach().clone()
                                         for k, v in self.model.state_dict().items()},
                    "config": self.config,
                    "best_f1": self.best_f1,
                    "epochs_done": self.tc.get("num_epochs", 0),
                },
                final_path,
            )
            logger.info("最终 checkpoint 已保存: %s", final_path)'''

assert old in t, "save_final 段未匹配"
open(P, "w", encoding="utf-8").write(t.replace(old, new))
print("patched")
