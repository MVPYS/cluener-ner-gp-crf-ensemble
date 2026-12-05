# -*- coding: utf-8 -*-
"""给 soft_fusion_v2.py 增加 --extra-scores（追加外部模型的候选分数列）

用法: --extra-scores recipe=outputs/gp_char/scores_gp_recipe_seed42.json
JSON 格式与 score_dump_gp.py 输出一致：samples: [[[start,end,type_idx,logit], ...], ...]
（start/end 为字符坐标，type_idx 为 ENTITY_TYPES 下标）
"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "soft_fusion_v2.py")
t = open(P, encoding="utf-8").read()

t = t.replace('''    ap.add_argument("--models", default="", help="GP 子集，逗号分隔；空=全部")''',
              '''    ap.add_argument("--models", default="", help="GP 子集，逗号分隔；空=全部")
    ap.add_argument("--extra-scores", default="",
                    help="额外模型分数 JSON：name=path，逗号分隔；追加为新的 GP 列")''')

old = '''    n = d["n_samples"]
    samples = per_sample_arrays(d)'''
new = '''    n = d["n_samples"]

    # 追加外部模型列（按 (start,end,type) 对齐；缺失 = NaN）
    if args.extra_scores:
        import json as _json
        for spec in args.extra_scores.split(","):
            spec = spec.strip()
            if not spec:
                continue
            name, rel = spec.split("=", 1)
            payload = _json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))
            lookup = [dict() for _ in range(n)]
            for s_idx, cands in enumerate(payload["samples"]):
                for (a, b, c, logit) in cands:
                    lookup[s_idx][(int(a), int(b), int(c))] = float(logit)
            extra = np.full((len(d["sid"]), 1), np.nan, np.float32)
            for k in range(len(d["sid"])):
                key = (int(d["start"][k]), int(d["end"][k]), int(d["type_idx"][k]))
                v = lookup[int(d["sid"][k])].get(key)
                if v is not None:
                    extra[k, 0] = v
            d["gp"] = np.concatenate([d["gp"], extra], axis=1)
            d["models"] = list(d["models"]) + [name]
            n_hit = int(np.sum(~np.isnan(extra)))
            print(f"追加模型 {name}: 命中候选 {n_hit}/{len(d['sid'])} "
                  f"({n_hit/len(d['sid'])*100:.1f}%)", flush=True)

    samples = per_sample_arrays(d)'''
assert old in t
t = t.replace(old, new)
open(P, "w", encoding="utf-8").write(t)
print("patched")
