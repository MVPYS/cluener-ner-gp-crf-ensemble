# -*- coding: utf-8 -*-
"""候选级软融合 + dev 五折 out-of-fold 调参评估（向量化版）

协议：dev 五折 OOF；每折超参只在其余四折选；平台中心选择；1000×bootstrap CI；
硬投票在同一 OOF 协议下重评。

用法：
  python scripts/soft_fusion_oof.py --output outputs/ensemble/soft_fusion_oof.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.dataset import NERDataset

ENTITY_TYPES = list(NERDataset.ENTITY2ID.keys())
TYPE2IDX = {t: i for i, t in enumerate(ENTITY_TYPES)}

GP_DUMPS = {
    "clean_s42": "outputs/gp_char/scores_gp_clean_seed42.json",
    "clean_s43": "outputs/gp_char/scores_gp_clean_seed43.json",
    "clean_s44": "outputs/gp_char/scores_gp_clean_seed44.json",
    "clean_s45": "outputs/gp_char/scores_gp_clean_seed45.json",
    "w03_s42": "outputs/gp_char/scores_gp_w03_seed42.json",
    "w03_s43": "outputs/gp_char/scores_gp_w03_seed43.json",
    "w03_s44": "outputs/gp_char/scores_gp_w03_seed44.json",
    "w03_s45": "outputs/gp_char/scores_gp_w03_seed45.json",
}
CRF_NPZ = "outputs/crf_char/scores_crf_clean_seed42.npz"
GP_HARD_CACHE = {"clean": "outputs/gp_char/gp_char_pred_cache.json",
                 "w03": "outputs/gp_char/w03_pred_cache.json"}
CRF_SPANS = "outputs/crf_char/crf_char_pred_spans.json"


def load_gold():
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    return [{tuple(int(x) if k < 2 else x for k, x in enumerate(e)) for e in s.get("entities", []) if len(e) == 3}
            for s in dev]


def load_gp_dumps():
    return {name: json.load(open(os.path.join(ROOT, rel), encoding="utf-8"))["samples"]
            for name, rel in GP_DUMPS.items()}


def crf_span_score(logmarg, start, end, tidx):
    b_tag, i_tag = 1 + 2 * tidx, 2 + 2 * tidx
    i, j = start + 1, end + 1
    if i >= logmarg.shape[0] or j >= logmarg.shape[0]:
        return -30.0
    s = float(logmarg[i, b_tag])
    if j > i:
        s += float(logmarg[i + 1:j + 1, i_tag].sum())
    return s


def build_candidates(gp, logmarg, gold):
    model_names = list(gp.keys())
    per_sample = []
    for idx in range(len(logmarg)):
        keys = {}
        for mi, name in enumerate(model_names):
            for i, j, c, logit in gp[name][idx]:
                key = (i - 1, j - 1, ENTITY_TYPES[c])
                if key[1] < key[0]:
                    continue
                row = keys.get(key)
                if row is None:
                    row = np.full(len(model_names), np.nan, dtype=np.float32)
                    keys[key] = row
                row[mi] = logit
        keys_list = list(keys.keys())
        mat = np.stack([keys[key] for key in keys_list]) if keys_list else np.zeros((0, len(model_names)), np.float32)
        crf = np.array([crf_span_score(logmarg[idx], k[0], k[1], TYPE2IDX[k[2]]) for k in keys_list], np.float32)
        gold_idx = np.array([i for i, k in enumerate(keys_list) if k in gold[idx]], dtype=np.int64)
        per_sample.append({"keys": keys_list, "mat": mat, "crf": crf,
                           "gold_idx": gold_idx, "n_gold": len(gold[idx])})
    return per_sample, model_names


def calibrate(per_sample, sample_ids, model_names):
    """GP: 以模型自身决策边界 logit=0 为 sigmoid 锚点，仅估尺度（IQR）；
    CRF: 无天然边界，用候选分数中位数作锚点。"""
    mats = np.concatenate([per_sample[s]["mat"] for s in sample_ids if len(per_sample[s]["mat"])])
    scales = []
    for mi in range(len(model_names)):
        v = mats[:, mi][~np.isnan(mats[:, mi])]
        scales.append(float(np.percentile(v, 75) - np.percentile(v, 25)) or 1.0)
    cv = np.concatenate([per_sample[s]["crf"] for s in sample_ids])
    crf_stats = (float(np.median(cv)), float(np.percentile(cv, 75) - np.percentile(cv, 25)) or 1.0)
    return scales, crf_stats


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def prep_scores(per_sample, sample_ids, scales, crf_stats, gp_floor,
                crf_sets=None, crf_mode="marginal"):
    """预先算好 p_gp（样本×候选）与 p_crf，避免在 alpha/tau 网格里重复计算"""
    out = []
    for s in sample_ids:
        d = per_sample[s]
        mat = d["mat"]
        if len(mat) == 0:
            out.append((np.zeros(0), np.zeros(0), d["gold_idx"], d["n_gold"]))
            continue
        p_sum = np.zeros(len(mat), dtype=np.float32)
        for mi, scale in enumerate(scales):
            z = mat[:, mi]
            present = ~np.isnan(z)
            p = sigmoid(z[present] / scale)
            p_sum[present] += np.where(p >= 0.5, p, 0.0)
        if crf_mode == "decoded" and crf_sets is not None:
            p_crf = np.array([1.0 if k in crf_sets[s] else 0.0 for k in d["keys"]], dtype=np.float32)
        else:
            p_crf = sigmoid((d["crf"] - crf_stats[0]) / crf_stats[1])
        out.append((p_sum, p_crf, d["gold_idx"], d["n_gold"]))
    return out


def grid_search(prepped, grid_a, grid_t):
    """返回 {(alpha,tau): F1}，向量化到样本级"""
    curve = {}
    for a in grid_a:
        for tau in grid_t:
            tp = fp = fn = 0
            for p_gp, p_crf, gold_idx, n_gold in prepped:
                if len(p_gp) == 0:
                    fn += n_gold
                    continue
                mask = (p_gp + a * p_crf) >= tau
                hit = int(mask[gold_idx].sum())
                tp += hit
                fp += int(mask.sum()) - hit
                fn += n_gold - hit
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
    best_score, best_cfg = -1, wins[0]
    for (a, t) in wins:
        vals = [curve.get((grid_a[min(max(ai[a] + da, 0), len(grid_a) - 1)],
                           grid_t[min(max(ti[t] + dt, 0), len(grid_t) - 1)]), 0.0)
                for da in (-1, 0, 1) for dt in (-1, 0, 1)]
        sc = float(np.mean(vals))
        if sc > best_score:
            best_score, best_cfg = sc, (a, t)
    return best_cfg


def eval_f1(preds_keys, gold, sample_ids):
    tp = fp = fn = 0
    for s in sample_ids:
        p, g = preds_keys[s], gold[s]
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return 2 * prec * rec / max(prec + rec, 1e-9), prec, rec


def bootstrap_ci(preds_keys, gold, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    n = len(gold)
    vals = []
    for _ in range(n_boot):
        sub = rng.choice(n, size=n, replace=True)
        f, _, _ = eval_f1(preds_keys, gold, sub.tolist())
        vals.append(f)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_hard_spans(cache_names):
    models = []
    for cache_name in cache_names:
        d = json.load(open(os.path.join(ROOT, GP_HARD_CACHE[cache_name]), encoding="utf-8"))
        for mi in range(d["n_models"]):
            models.append([{tuple(x) for x in d["preds"][s][mi]} for s in range(len(d["preds"]))])
    return models


def predict_hard(models, sample_ids, k, crf_spans=None, crf_weight=0):
    out = {}
    for s in sample_ids:
        votes = {}
        for m in models:
            for sp in m[s]:
                votes[sp] = votes.get(sp, 0) + 1
        if crf_spans is not None and crf_weight:
            for sp in crf_spans[s]:
                votes[sp] = votes.get(sp, 0) + crf_weight
        out[s] = {sp for sp, c in votes.items() if c >= k}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="outputs/ensemble/soft_fusion_oof.json")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--models", default="", help="GP 模型子集，逗号分隔；空=全部 8 个")
    ap.add_argument("--crf-support", choices=["decoded", "marginal"], default="decoded")
    args = ap.parse_args()

    gold = load_gold()
    n = len(gold)
    gp = load_gp_dumps()
    if args.models:
        keep = [m.strip() for m in args.models.split(",") if m.strip()]
        gp = {k: v for k, v in gp.items() if k in keep}
        print("使用模型:", list(gp.keys()), flush=True)
    z = np.load(os.path.join(ROOT, CRF_NPZ), allow_pickle=True)
    logmarg = z["logmarg"].astype(np.float32)
    per_sample, model_names = build_candidates(gp, logmarg, gold)
    n_cand = sum(len(p["keys"]) for p in per_sample)
    print(f"样本 {n}，候选 {n_cand}（{n_cand/n:.1f}/样本）", flush=True)

    gp_floor = []
    for mi in range(len(model_names)):
        v = np.concatenate([p["mat"][:, mi] for p in per_sample if len(p["mat"])])
        gp_floor.append(float(np.percentile(v[~np.isnan(v)], 5)))

    crf_raw = json.load(open(os.path.join(ROOT, CRF_SPANS), encoding="utf-8"))
    crf_preds = crf_raw["preds"] if isinstance(crf_raw, dict) else crf_raw
    crf_sets = [{tuple(x) for x in s} for s in crf_preds]

    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    folds = np.zeros(n, dtype=int)
    for i, idx in enumerate(perm):
        folds[idx] = i % args.n_folds

    grid_a = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    grid_t = [round(x, 2) for x in np.arange(0.50, 8.01, 0.25)]

    oof_keys = [set() for _ in range(n)]
    chosen = {}
    for f in range(args.n_folds):
        tune_ids = [s for s in range(n) if folds[s] != f]
        held_ids = [s for s in range(n) if folds[s] == f]
        stats, crf_stats = calibrate(per_sample, tune_ids, model_names)
        curve = grid_search(prep_scores(per_sample, tune_ids, stats, crf_stats, gp_floor,
                                        crf_sets, args.crf_support), grid_a, grid_t)
        a, t = platform_centre(curve, grid_a, grid_t)
        chosen[f] = {"alpha": a, "tau": t, "tune_f1": round(curve[(a, t)], 4)}
        prepped = prep_scores(per_sample, held_ids, stats, crf_stats, gp_floor,
                              crf_sets, args.crf_support)
        for s, (p_gp, p_crf, _, _) in zip(held_ids, prepped):
            mask = (p_gp + a * p_crf) >= t
            oof_keys[s] = {per_sample[s]["keys"][i] for i in np.nonzero(mask)[0]}
        print(f"fold {f}: alpha={a} tau={t} tune_f1={curve[(a,t)]:.4f}", flush=True)

    soft_f1, soft_p, soft_r = eval_f1(oof_keys, gold, list(range(n)))
    per_fold = [round(eval_f1(oof_keys, gold, [s for s in range(n) if folds[s] == f])[0], 4)
                for f in range(args.n_folds)]
    ci = bootstrap_ci(oof_keys, gold, args.n_boot)
    print(f"SOFT OOF: F1={soft_f1:.4f} P={soft_p:.4f} R={soft_r:.4f} folds={per_fold} CI={[round(x,4) for x in ci]}", flush=True)

    crf_spans_raw = json.load(open(os.path.join(ROOT, CRF_SPANS), encoding="utf-8"))
    crf_spans = crf_spans_raw["preds"] if isinstance(crf_spans_raw, dict) else crf_spans_raw
    crf_spans = [{tuple(x) for x in s} for s in crf_spans]

    hard_results = {}
    for tag, cache_names, use_crf in (("clean4", ["clean"], False), ("w03_4", ["w03"], False),
                                      ("clean4_crf", ["clean"], True), ("w03_4_crf", ["w03"], True)):
        models = load_hard_spans(cache_names)
        k_grid = [2, 2.5, 3, 3.5, 4, 5] if use_crf else [1, 2, 3, 4]
        oof = [set() for _ in range(n)]
        k_sel = {}
        for f in range(args.n_folds):
            tune_ids = [s for s in range(n) if folds[s] != f]
            held_ids = [s for s in range(n) if folds[s] == f]
            curve = {k: eval_f1(predict_hard(models, tune_ids, k, crf_spans if use_crf else None, 1 if use_crf else 0),
                                gold, tune_ids)[0] for k in k_grid}
            best = max(curve.values())
            wins = [k for k, v in curve.items() if v >= best - 0.002]
            kk = float(np.mean(wins))
            k_sel[f] = round(kk, 3)
            for s, p in predict_hard(models, held_ids, kk, crf_spans if use_crf else None, 1 if use_crf else 0).items():
                oof[s] = p
        f1, p_, r_ = eval_f1(oof, gold, list(range(n)))
        hard_results[tag] = {"f1": round(f1, 4), "p": round(p_, 4), "r": round(r_, 4),
                             "folds": [round(eval_f1(oof, gold, [s for s in range(n) if folds[s] == f])[0], 4)
                                       for f in range(args.n_folds)],
                             "ci": [round(x, 4) for x in bootstrap_ci(oof, gold, args.n_boot)],
                             "k_per_fold": k_sel}
        print(f"HARD[{tag}] OOF F1={f1:.4f} k={k_sel}", flush=True)

    payload = {
        "protocol": {"tuning": "dev 5-fold OOF; hyperparams chosen on other 4 folds",
                     "selection": "platform centre (within 0.002 of max, best 3x3 neighbourhood mean)",
                     "bootstrap": args.n_boot, "alpha_grid": grid_a, "tau_grid": grid_t,
                     "gp_floor_percentile": 5, "fold_seed": 42},
        "soft_fusion": {"f1": round(soft_f1, 4), "p": round(soft_p, 4), "r": round(soft_r, 4),
                        "folds": per_fold, "ci": [round(x, 4) for x in ci],
                        "config_per_fold": chosen, "models": model_names},
        "hard_vote_baselines": hard_results,
    }
    dst = os.path.join(ROOT, args.output)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(payload, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved:", dst, flush=True)


if __name__ == "__main__":
    main()
