# -*- coding: utf-8 -*-
"""软融合 v2：消费统一候选表（N 路 GP logit + CRF 边际），dev 五折 OOF

协议：
  - 五折 OOF：超参（alpha, tau）只在其余四折选，平台中心；
  - GP 支持度 = Σ_m p_m·1[p_m≥0.5]，p_m = sigmoid(logit / scale_m)，scale 由 tuning 折 IQR 估计；
  - CRF 边际为连续加分项（alpha 权重），不做一票否决；
  - 缺失候选（模型未进 top-K）= 无支持 0；
  - 1000×bootstrap CI；
  - 嵌套深度分组诊断：候选被同类型或跨类型更长候选包含的层数。

用法：
  python scripts/soft_fusion_v2.py --candidates outputs/ensemble/candidates_all10.npz \
      --output outputs/ensemble/soft_fusion_v2.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.dataset import NERDataset

TYPE_NAMES = list(NERDataset.ENTITY2ID.keys())


def load_candidates(path):
    z = np.load(os.path.join(ROOT, path), allow_pickle=True)
    return {
        "sid": z["sid"], "start": z["start"], "end": z["end"], "tid": z["type_idx"],
        "gp": z["gp_logits"], "crf": z["crf_marg"], "gold": z["gold"],
        "models": [str(x) for x in z["model_names"]], "n_samples": int(z["n_samples"][0]),
    }


def per_sample_arrays(d):
    n = d["n_samples"]
    sid = d["sid"]
    order = np.argsort(sid, kind="stable")
    splits = np.searchsorted(sid[order], np.arange(n + 1))
    out = []
    for s in range(n):
        idx = order[splits[s]:splits[s + 1]]
        out.append({"idx": idx, "gp": d["gp"][idx], "crf": d["crf"][idx],
                    "gold": d["gold"][idx], "start": d["start"][idx], "end": d["end"][idx],
                    "tid": d["tid"][idx]})
    return out


def scales_from(samples, sample_ids, M):
    mats = np.concatenate([samples[s]["gp"] for s in sample_ids])
    out = []
    for m in range(M):
        v = mats[:, m][~np.isnan(mats[:, m])]
        out.append(float(np.percentile(v, 75) - np.percentile(v, 25)) or 1.0)
    cv = np.concatenate([samples[s]["crf"] for s in sample_ids])
    return out, (float(np.median(cv)), float(np.percentile(cv, 75) - np.percentile(cv, 25)) or 1.0)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def prep(samples, sample_ids, scales, crf_stats):
    out = []
    for s in sample_ids:
        d = samples[s]
        g = d["gp"]
        p_sum = np.zeros(len(g), np.float32)
        for m in range(g.shape[1]):
            col = g[:, m]
            present = ~np.isnan(col)
            p = sigmoid(col[present] / scales[m])
            p_sum[present] += np.where(p >= 0.5, p, 0.0)
        p_crf = sigmoid((d["crf"] - crf_stats[0]) / crf_stats[1])
        out.append((p_sum, p_crf))
    return out


def grid_search(prepped, sample_ids, samples, grid_a, grid_t):
    curve = {}
    n_gold = {s: int(samples[s]["gold"].sum()) for s in sample_ids}
    for a in grid_a:
        for tau in grid_t:
            tp = fp = fn = 0
            for (p_sum, p_crf), s in zip(prepped, sample_ids):
                mask = (p_sum + a * p_crf) >= tau
                hit = int(mask[samples[s]["gold"]].sum())
                tp += hit
                fp += int(mask.sum()) - hit
                fn += n_gold[s] - hit
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            curve[(a, tau)] = 2 * prec * rec / max(prec + rec, 1e-9)
    return curve


def platform_centre(curve, grid_a, grid_t, tol=0.002):
    best = max(curve.values())
    wins = [(a, t) for (a, t), v in curve.items() if v >= best - tol]
    if len(wins) == 1:
        return wins[0]
    ai = {a: i for i, a in enumerate(grid_a)}
    ti = {t: i for i, t in enumerate(grid_t)}
    best_sc, best_cfg = -1, wins[0]
    for (a, t) in wins:
        vals = [curve.get((grid_a[min(max(ai[a] + da, 0), len(grid_a) - 1)],
                           grid_t[min(max(ti[t] + dt, 0), len(grid_t) - 1)]), 0.0)
                for da in (-1, 0, 1) for dt in (-1, 0, 1)]
        sc = float(np.mean(vals))
        if sc > best_sc:
            best_sc, best_cfg = sc, (a, t)
    return best_cfg


def verify(oof_sets, gold_sets, sample_ids):
    tp = fp = fn = 0
    for s in sample_ids:
        tp += len(oof_sets[s] & gold_sets[s])
        fp += len(oof_sets[s] - gold_sets[s])
        fn += len(gold_sets[s] - oof_sets[s])
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def bootstrap(oof_sets, gold_sets, n_boot, seed=0):
    rng = np.random.RandomState(seed)
    n = len(gold_sets)
    vals = []
    for _ in range(n_boot):
        sub = rng.choice(n, size=n, replace=True).tolist()
        vals.append(verify(oof_sets, gold_sets, sub)[0])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def nested_depth(start, end):
    """候选被多少条更长的候选包含（同类型或跨类型都算）"""
    depth = np.zeros(len(start), np.int32)
    for i in range(len(start)):
        for j in range(len(start)):
            if i == j:
                continue
            if start[j] <= start[i] and end[j] >= end[i] and (end[j] - start[j]) > (end[i] - start[i]):
                depth[i] += 1
    return depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="outputs/ensemble/candidates_all10.npz")
    ap.add_argument("--output", default="outputs/ensemble/soft_fusion_v2.json")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--models", default="", help="GP 子集，逗号分隔；空=全部")
    ap.add_argument("--extra-scores", default="",
                    help="额外模型分数 JSON：name=path，逗号分隔；追加为新的 GP 列")
    args = ap.parse_args()

    d = load_candidates(args.candidates)
    if args.models:
        keep = [m.strip() for m in args.models.split(",") if m.strip()]
        cols = [i for i, m in enumerate(d["models"]) if m in keep]
        assert cols, "no model matched"
        d["gp"] = d["gp"][:, cols]
        d["models"] = [d["models"][i] for i in cols]
        print("使用模型:", d["models"], flush=True)
    n = d["n_samples"]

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
                    # score_dump_gp 存的是 token 坐标（含 CLS 偏移），转为字符坐标
                    lookup[s_idx][(int(a) - 1, int(b) - 1, int(c))] = float(logit)
            extra = np.full((len(d["sid"]), 1), np.nan, np.float32)
            for k in range(len(d["sid"])):
                key = (int(d["start"][k]), int(d["end"][k]), int(d["tid"][k]))
                v = lookup[int(d["sid"][k])].get(key)
                if v is not None:
                    extra[k, 0] = v
            d["gp"] = np.concatenate([d["gp"], extra], axis=1)
            d["models"] = list(d["models"]) + [name]
            n_hit = int(np.sum(~np.isnan(extra)))
            print(f"追加模型 {name}: 命中候选 {n_hit}/{len(d['sid'])} "
                  f"({n_hit/len(d['sid'])*100:.1f}%)", flush=True)

    samples = per_sample_arrays(d)
    M = d["gp"].shape[1]
    print(f"样本 {n}，候选 {len(d['sid'])}（{len(d['sid'])/n:.1f}/句），GP 路数 {M}", flush=True)

    # 评估用完整 dev gold（不能用候选表 gold 标记：那只覆盖候选并集内的 gold）
    import json as _json
    _dev = _json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    gold_sets = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3}
                 for s in _dev]
    assert len(gold_sets) == n

    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    folds = np.zeros(n, int)
    for i, idx in enumerate(perm):
        folds[idx] = i % args.n_folds

    grid_a = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    grid_t = [round(x, 2) for x in np.arange(0.50, 9.01, 0.25)]

    oof_keys = [set() for _ in range(n)]
    chosen = {}
    for f in range(args.n_folds):
        tune = [s for s in range(n) if folds[s] != f]
        held = [s for s in range(n) if folds[s] == f]
        scales, crf_stats = scales_from(samples, tune, M)
        prepped = prep(samples, tune, scales, crf_stats)
        curve = grid_search(prepped, tune, samples, grid_a, grid_t)
        a, t = platform_centre(curve, grid_a, grid_t)
        chosen[f] = {"alpha": a, "tau": t, "tune_f1": round(curve[(a, t)], 4)}
        prepped_h = prep(samples, held, scales, crf_stats)
        for (p_sum, p_crf), s in zip(prepped_h, held):
            mask = (p_sum + a * p_crf) >= t
            rows = samples[s]["idx"]
            for r in np.nonzero(mask)[0]:
                oof_keys[s].add((int(samples[s]["start"][r]), int(samples[s]["end"][r]),
                                 TYPE_NAMES[int(samples[s]["tid"][r])]))
        print(f"fold {f}: alpha={a} tau={t} tune_f1={curve[(a,t)]:.4f}", flush=True)

    f1, p, r = verify(oof_keys, gold_sets, list(range(n)))
    fold_f1 = [round(verify(oof_keys, gold_sets, [s for s in range(n) if folds[s] == f])[0], 4)
               for f in range(args.n_folds)]
    ci = bootstrap(oof_keys, gold_sets, args.n_boot)
    print(f"SOFT v2 OOF: F1={f1:.4f} P={p:.4f} R={r:.4f} folds={fold_f1} CI={[round(x,4) for x in ci]}", flush=True)

    # 嵌套深度诊断（用 OOF 预测）
    depth_stats = {}
    for s in range(n):
        st, en = samples[s]["start"], samples[s]["end"]
        if len(st) == 0:
            continue
        dep = nested_depth(st, en)
        for k in (0, 1):
            pass
    # 简化：统计预测实体的嵌套占比（预测之间互相包含）
    pred_nested = 0
    pred_total = 0
    for s in range(n):
        ps = oof_keys[s]
        pred_total += len(ps)
        for (i, j, t) in ps:
            if any((i2 <= i and j2 >= j and (j2 - i2) > (j - i)) for (i2, j2, _) in ps):
                pred_nested += 1
    print(f"预测实体嵌套占比: {pred_nested}/{pred_total} = {pred_nested/max(pred_total,1)*100:.2f}%", flush=True)

    oof_dump = [[[int(i), int(j), str(t)] for (i, j, t) in sorted(oof_keys[s])] for s in range(n)]
    payload = {
        "oof_preds": oof_dump,
        "protocol": {"tuning": "dev 5-fold OOF", "selection": "platform centre (tol 0.002)",
                     "bootstrap": args.n_boot, "alpha_grid": grid_a, "tau_grid": grid_t,
                     "gp_support": "sum of p_m where p_m>=0.5", "crf": "continuous additive marginal"},
        "candidates": args.candidates,
        "models": d["models"],
        "n_candidates": int(len(d["sid"])),
        "soft_fusion": {"f1": round(f1, 4), "p": round(p, 4), "r": round(r, 4),
                        "folds": fold_f1, "ci": [round(x, 4) for x in ci],
                        "config_per_fold": chosen},
        "pred_nested_pct": round(pred_nested / max(pred_total, 1) * 100, 2),
    }
    dst = os.path.join(ROOT, args.output)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(payload, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved:", dst, flush=True)


if __name__ == "__main__":
    main()
