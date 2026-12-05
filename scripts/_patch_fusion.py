# -*- coding: utf-8 -*-
"""修正 soft_fusion_oof.py：支持度和 + GP 决策边界锚点 + 阈值网格扩大"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "soft_fusion_oof.py")
t = open(P, encoding="utf-8").read()

old1 = '''def calibrate(per_sample, sample_ids, model_names):
    mats = np.concatenate([per_sample[s]["mat"] for s in sample_ids if len(per_sample[s]["mat"])])
    stats = []
    for mi in range(len(model_names)):
        v = mats[:, mi][~np.isnan(mats[:, mi])]
        med = float(np.median(v))
        iqr = float(np.percentile(v, 75) - np.percentile(v, 25)) or 1.0
        stats.append((med, iqr))
    cv = np.concatenate([per_sample[s]["crf"] for s in sample_ids])
    crf_stats = (float(np.median(cv)), float(np.percentile(cv, 75) - np.percentile(cv, 25)) or 1.0)
    return stats, crf_stats'''

new1 = '''def calibrate(per_sample, sample_ids, model_names):
    """GP: 以模型自身决策边界 logit=0 为 sigmoid 锚点，仅估尺度（IQR）；
    CRF: 无天然边界，用候选分数中位数作锚点。"""
    mats = np.concatenate([per_sample[s]["mat"] for s in sample_ids if len(per_sample[s]["mat"])])
    scales = []
    for mi in range(len(model_names)):
        v = mats[:, mi][~np.isnan(mats[:, mi])]
        scales.append(float(np.percentile(v, 75) - np.percentile(v, 25)) or 1.0)
    cv = np.concatenate([per_sample[s]["crf"] for s in sample_ids])
    crf_stats = (float(np.median(cv)), float(np.percentile(cv, 75) - np.percentile(cv, 25)) or 1.0)
    return scales, crf_stats'''

old2 = '''def prep_scores(per_sample, sample_ids, stats, crf_stats, gp_floor):'''
new2 = '''def prep_scores(per_sample, sample_ids, scales, crf_stats, gp_floor):'''

old3 = '''        ps = []
        for mi, (med, iqr) in enumerate(stats):
            z = mat[:, mi].copy()
            miss = np.isnan(z)
            z[miss] = gp_floor[mi]
            ps.append(sigmoid((z - med) / iqr))
        p_gp = np.mean(ps, axis=0)
        p_crf = sigmoid((d["crf"] - crf_stats[0]) / crf_stats[1])
        out.append((p_gp, p_crf, d["gold_idx"], d["n_gold"]))'''

new3 = '''        p_sum = np.zeros(len(mat), dtype=np.float32)
        for mi, scale in enumerate(scales):
            z = mat[:, mi]
            present = ~np.isnan(z)
            p_sum[present] += sigmoid(z[present] / scale)
        p_crf = sigmoid((d["crf"] - crf_stats[0]) / crf_stats[1])
        out.append((p_sum, p_crf, d["gold_idx"], d["n_gold"]))'''

subs = [
    (old1, new1), (old2, new2), (old3, new3),
    ('''                mask = (p_gp + a * p_crf) >= t''', '''                mask = (p_gp + a * p_crf) >= tau'''),
    ('''    for a in grid_a:
        for t in grid_t:''', '''    for a in grid_a:
        for tau in grid_t:'''),
    ('''            curve[(a, t)] = 2 * prec * rec / max(prec + rec, 1e-9)''',
     '''            curve[(a, tau)] = 2 * prec * rec / max(prec + rec, 1e-9)'''),
    ('''    grid_a = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    grid_t = [round(x, 2) for x in np.arange(0.20, 0.96, 0.05)]''',
     '''    grid_a = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    grid_t = [round(x, 2) for x in np.arange(0.50, 5.01, 0.25)]'''),
]
missing = []
for old, new in subs:
    if old not in t:
        missing.append(old.splitlines()[0][:50])
    t = t.replace(old, new)
open(P, "w", encoding="utf-8").write(t)
print("patched; missing:", missing)
