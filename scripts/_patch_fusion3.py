# -*- coding: utf-8 -*-
"""软融合脚本扩展：模型子集 + CRF 支持度（解码 span）两种模式"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "soft_fusion_oof.py")
t = open(P, encoding="utf-8").read()

# 1) 新增参数
t = t.replace('''    ap.add_argument("--n-boot", type=int, default=1000)''',
              '''    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--models", default="", help="GP 模型子集，逗号分隔；空=全部 8 个")
    ap.add_argument("--crf-support", choices=["decoded", "marginal"], default="decoded")''')

# 2) 模型子集过滤（在 build_candidates 之前）
t = t.replace('''    gp = load_gp_dumps()''',
              '''    gp = load_gp_dumps()
    if args.models:
        keep = [m.strip() for m in args.models.split(",") if m.strip()]
        gp = {k: v for k, v in gp.items() if k in keep}
        print("使用模型:", list(gp.keys()), flush=True)''')

# 3) prep_scores 支持 decoded 模式：需要 crf 解码 span 集合
t = t.replace('''def prep_scores(per_sample, sample_ids, scales, crf_stats, gp_floor):''',
              '''def prep_scores(per_sample, sample_ids, scales, crf_stats, gp_floor,
                crf_sets=None, crf_mode="marginal"):''')

t = t.replace('''        p_crf = sigmoid((d["crf"] - crf_stats[0]) / crf_stats[1])
        out.append((p_sum, p_crf, d["gold_idx"], d["n_gold"]))''',
              '''        if crf_mode == "decoded" and crf_sets is not None:
            p_crf = np.array([1.0 if k in crf_sets[s] else 0.0 for k in d["keys"]], dtype=np.float32)
        else:
            p_crf = sigmoid((d["crf"] - crf_stats[0]) / crf_stats[1])
        out.append((p_sum, p_crf, d["gold_idx"], d["n_gold"]))''')

# 4) 调用处传参
t = t.replace('''        curve = grid_search(prep_scores(per_sample, tune_ids, stats, crf_stats, gp_floor), grid_a, grid_t)''',
              '''        curve = grid_search(prep_scores(per_sample, tune_ids, stats, crf_stats, gp_floor,
                                        crf_sets, args.crf_support), grid_a, grid_t)''')
t = t.replace('''        prepped = prep_scores(per_sample, held_ids, stats, crf_stats, gp_floor)''',
              '''        prepped = prep_scores(per_sample, held_ids, stats, crf_stats, gp_floor,
                              crf_sets, args.crf_support)''')

# 5) 提前加载 CRF 解码 span（在 fold 循环之前）
t = t.replace('''    rng = np.random.RandomState(42)''',
              '''    crf_raw = json.load(open(os.path.join(ROOT, CRF_SPANS), encoding="utf-8"))
    crf_preds = crf_raw["preds"] if isinstance(crf_raw, dict) else crf_raw
    crf_sets = [{tuple(x) for x in s} for s in crf_preds]

    rng = np.random.RandomState(42)''')

# 6) alpha 网格扩到 3
t = t.replace('''    grid_a = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]''',
              '''    grid_a = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]''')

open(P, "w", encoding="utf-8").write(t)
print("patched")
