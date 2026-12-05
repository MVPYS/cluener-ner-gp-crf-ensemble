# -*- coding: utf-8 -*-
"""封装 artifact 验证：加载 + 预测示例"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.gp_ensemble_model import GPEnsembleModel

model = GPEnsembleModel.load("outputs/gp_char/gp_ensemble_model_char.pt")
print("模型数:", model.n_models, "| 阈值:", model.thresholds)

samples = [
    "浙商银行企业信贷部叶老桂博士从另一个角度对五道门槛进行了解读。",
    "温格的球队终于又踢了一场经典的比赛，2比1战胜曼联之后枪手仍然留在了夺冠集团之内",
    "彭小军认为，国内银行现在走的是台湾的发卡模式，先通过跑马圈地再在竞争中立足。",
    "现役DotA明星选手，担任SOLO位的世界第一影魔Pis（卜严骏），",
]
for text in samples:
    ents = model.predict(text)
    print(f"\n{text}")
    for e in ents:
        print(f"  [{e['type']}] {e['text']} ({e['start']}-{e['end']})")
    single = model.predict_single(text)
    print("  单模型:", [(e["text"], e["type"]) for e in single])
