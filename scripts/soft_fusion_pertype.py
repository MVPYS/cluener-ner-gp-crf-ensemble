# -*- coding: utf-8 -*-
"""类型级阈值诊断（五折 OOF）：每类型独立阈值 vs 全局阈值

评分方式与 soft_fusion_v2 一致：GP 支持度和 Σ p_m·1[p_m≥0.5]，p_m=sigmoid(logit/IQR_m)，
CRF 连续加分（alpha 固定为 0，只诊断阈值维度；alpha 已在主流程选出）。

用法：
  python scripts/soft_fusion_pertype.py --candidates outputs/ensemble/candidates_all10.npz \
      --output outputs/ensemble/pertype_threshold_oof.json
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


def load(path):
    z = np.load(os.path.join(ROOT, path), allow_pickle=False)
    return {k: z[k] for k in ("sid", "start", "end", "type_idx", "gp_logits", "crf_marg", "gold", "n_samples")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="outputs/ensemble/candidates_all10.npz")
    ap.add_argument("--output", default="outputs/ensemble/pertype_threshold_oof.json")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    d = load(args.candidates)
    n = int(d["n_samples"][0])
    sid = d["sid"]
    order = np.argsort(sid, kind="stable")
    splits = np.searchsorted(sid[order], np.arange(n + 1))
    samples = []
    for s in range(n):
        idx = order[splits[s]:splits[s + 1]]
        samples.append({
            "gp": d["gp_logits"][idx], "gold": d["gold"][idx],
            "start": d["start"][idx], "end": d["end"][idx], "tid": d["type_idx"][idx],
        })
    print("样本", n, "候选", len(sid), flush=True)

    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    folds = np.zeros(n, int)
    for i, idx in enumerate(perm):
        folds[idx] = i % args.n_folds

    grid = [round(x, 2) for x in np.arange(0.5, 6.01, 0.25)]

    def support(sample_ids):
        mats = np.concatenate([samples[s]["gp"] for s in sample_ids])
        out = []
        for m in range(mats.shape[1]):
            v = mats[:, m][~np.isnan(mats[:, m])]
            out.append(float(np.percentile(v, 75) - np.percentile(v, 25)) or 1.0)
        return out

    def psum(sample_ids, scales):
        res = []
        for s in sample_ids:
            g = samples[s]["gp"]
            p = np.zeros(len(g), np.float32)
            for m in range(g.shape[1]):
                col = g[:, m]
                pres = ~np.isnan(col)
                v = 1.0 / (1.0 + np.exp(-col[pres] / scales[m]))
                p[pres] += np.where(v >= 0.5, v, 0.0)
            res.append(p)
        return res

    oof = [set() for _ in range(n)]
    chosen = {}
    for f in range(args.n_folds):
        tune = [s for s in range(n) if folds[s] != f]
        held = [s for s in range(n) if folds[s] == f]
        scales = support(tune)
        p_tune = psum(tune, scales)
        # 每类型独立阈值：最大化该类型 F1
        best_t = {}
        for ti, tname in enumerate(TYPE_NAMES):
            best = (-1, grid[0])
            for tau in grid:
                tp = fp = fn = 0
                for p, s in zip(p_tune, tune):
                    g = samples[s]
                    mask = p >= tau
                    is_t = g["tid"] == ti
                    hit = int((mask & is_t & g["gold"]).sum())
                    tp += hit
                    fp += int((mask & is_t).sum()) - hit
                    fn += int((g["gold"] & is_t).sum()) - hit
                prec = tp / max(tp + fp, 1)
                rec = tp / max(tp + fn, 1)
                f1 = 2 * prec * rec / max(prec + rec, 1e-9)
                if f1 > best[0]:
                    best = (f1, tau)
            best_t[ti] = best[1]
        chosen[f] = {TYPE_NAMES[ti]: best_t[ti] for ti in best_t}
        p_held = psum(held, scales)
        for p, s in zip(p_held, held):
            g = samples[s]
            keep = p >= np.array([best_t[int(t)] for t in g["tid"]])
            for k in np.nonzero(keep)[0]:
                oof[s].add((int(g["start"][k]), int(g["end"][k]), TYPE_NAMES[int(g["tid"][k])]))
        print(f"fold {f} 阈值: {chosen[f]}", flush=True)

    gold_sets = []
    for s in range(n):
        g = samples[s]
        gold_sets.append({(int(g["start"][k]), int(g["end"][k]), TYPE_NAMES[int(g["tid"][k])])
                          for k in np.nonzero(g["gold"])[0]})

    def f1_of(ids):
        tp = fp = fn = 0
        for s in ids:
            tp += len(oof[s] & gold_sets[s])
            fp += len(oof[s] - gold_sets[s])
            fn += len(gold_sets[s] - oof[s])
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        return 2 * p * r / max(p + r, 1e-9), p, r

    f1, p, r = f1_of(list(range(n)))
    per_fold = [round(f1_of([s for s in range(n) if folds[s] == f])[0], 4) for f in range(args.n_folds)]
    rng2 = np.random.RandomState(0)
    vals = [f1_of(rng2.choice(n, n, replace=True).tolist())[0] for _ in range(args.n_boot)]
    ci = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
    print(f"PER-TYPE OOF: F1={f1:.4f} P={p:.4f} R={r:.4f} folds={per_fold} CI={[round(x,4) for x in ci]}", flush=True)

    json.dump({"f1": round(f1, 4), "p": round(p, 4), "r": round(r, 4),
               "folds": per_fold, "ci": [round(x, 4) for x in ci],
               "thresholds_per_fold": chosen},
              open(os.path.join(ROOT, args.output), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved:", args.output, flush=True)


if __name__ == "__main__":
    main()
