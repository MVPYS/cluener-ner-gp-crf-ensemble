# -*- coding: utf-8 -*-
"""修正：仅累计支持该候选的模型概率 + 阈值网格扩到 8 + 硬投票返回 dict"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "soft_fusion_oof.py")
t = open(P, encoding="utf-8").read()

subs = [
    # 1) 只累计 p>=0.5 的支持
    ('''        p_sum = np.zeros(len(mat), dtype=np.float32)
        for mi, scale in enumerate(scales):
            z = mat[:, mi]
            present = ~np.isnan(z)
            p_sum[present] += sigmoid(z[present] / scale)''',
     '''        p_sum = np.zeros(len(mat), dtype=np.float32)
        for mi, scale in enumerate(scales):
            z = mat[:, mi]
            present = ~np.isnan(z)
            p = sigmoid(z[present] / scale)
            p_sum[present] += np.where(p >= 0.5, p, 0.0)'''),
    # 2) 阈值网格扩到 8
    ('''    grid_t = [round(x, 2) for x in np.arange(0.50, 5.01, 0.25)]''',
     '''    grid_t = [round(x, 2) for x in np.arange(0.50, 8.01, 0.25)]'''),
    # 3) 硬投票返回 dict（按全局样本 id）
    ('''def predict_hard(models, sample_ids, k, crf_spans=None, crf_weight=0):
    out = []
    for s in sample_ids:''',
     '''def predict_hard(models, sample_ids, k, crf_spans=None, crf_weight=0):
    out = {}
    for s in sample_ids:'''),
    ('''        out.append({sp for sp, c in votes.items() if c >= k})
    return out''',
     '''        out[s] = {sp for sp, c in votes.items() if c >= k}
    return out'''),
    ('''            for s, p in zip(held_ids, predict_hard(models, held_ids, kk, crf_spans if use_crf else None, 1 if use_crf else 0)):
                oof[s] = p''',
     '''            for s, p in predict_hard(models, held_ids, kk, crf_spans if use_crf else None, 1 if use_crf else 0).items():
                oof[s] = p'''),
]

missing = []
for old, new in subs:
    if old not in t:
        missing.append(old.splitlines()[0][:60])
    t = t.replace(old, new)
open(P, "w", encoding="utf-8").write(t)
print("patched; missing:", missing)
