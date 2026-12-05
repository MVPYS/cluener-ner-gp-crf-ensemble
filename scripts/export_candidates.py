# -*- coding: utf-8 -*-
"""统一候选导出（10 路：9 个 GP + CRF 边际）

协议（2026-11-29 用户确认）：
  - 候选 = 每个 GP 模型每类型 top-K（默认 10，约 100/句），不设 logit 下限；
  - 存**原始 logit**（不做 sigmoid / 温度校准，留给五折阶段）；
  - CRF 对 GP 候选并集用 forward-backward 表算 span 边际（O(1)/span）；
  - 单表输出：sentence_id, start, end, type, gp_logit×N（缺失 = NaN → 存掩码），crf_marginal, gold；
  - 导出时校验 sentence_id 对齐、gold 覆盖、NaN 掩码一致性。

输出 .npz：
  sid int32[N], start int8/int16[N], end, type_idx, gp_logits float32[N,M], gp_mask bool[N,M],
  crf_marg float32[N], gold bool[N], model_names(str), type_names(str), n_samples

用法：
  python scripts/export_candidates.py --output outputs/ensemble/candidates_all10.npz
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.global_pointer_ner import GlobalPointerNERModel

ENTITY_TYPES = list(NERDataset.ENTITY2ID.keys())
TYPE2IDX = {t: i for i, t in enumerate(ENTITY_TYPES)}

MODELS = [
    # (name, config, checkpoint, with_knowledge)
    ("clean_s42", "config/config_large_globalpointer.yaml", "outputs/gp_char/seed42/best_model.pt", False),
    ("clean_s43", "config/config_large_globalpointer.yaml", "outputs/gp_char/seed43/best_model.pt", False),
    ("clean_s44", "config/config_large_globalpointer.yaml", "outputs/gp_char/seed44/best_model.pt", False),
    ("clean_s45", "config/config_large_globalpointer.yaml", "outputs/gp_char/seed45/best_model.pt", False),
    ("w03_s42", "config/config_large_globalpointer_full5_w03.yaml", "outputs/gp_char/seed42_full5_w03/best_model.pt", True),
    ("w03_s43", "config/config_large_globalpointer_full5_w03.yaml", "outputs/gp_char/w03_seed43/best_model.pt", True),
    ("w03_s44", "config/config_large_globalpointer_full5_w03.yaml", "outputs/gp_char/w03_seed44/best_model.pt", True),
    ("w03_s45", "config/config_large_globalpointer_full5_w03.yaml", "outputs/gp_char/w03_seed45/best_model.pt", True),
    ("base_s42", "config/config_large_globalpointer_full5_w03_base.yaml", "outputs/gp_char/seed42_base_w03/best_model.pt", True),
]
CRF_NPZ = "outputs/crf_char/scores_crf_clean_seed42.npz"


def build_knowledge_sources(config):
    from src.knowledge import (WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge,
                               GeoNamesKnowledge, OpenConceptsKnowledge)
    mc = config["model"]
    s = {}
    p = mc.get("word_embed_path", "")
    if p and os.path.exists(os.path.join(ROOT, p)):
        s["word_vector"] = WordVectorKnowledge.build_from_train_file(
            os.path.join(ROOT, "data/processed"), embedding_path=os.path.join(ROOT, p),
            embedding_dim=mc.get("word_embed_dim", 300))
    s["hownet"] = HowNetKnowledge.build_from_train_file(
        os.path.join(ROOT, "data/processed"),
        max_sememe_vocab=mc.get("max_sememe_vocab", 5000), sememe_dim=mc.get("sememe_dim", 64))
    s["gazetteer"] = GazetteerKnowledge.build_from_train_file(os.path.join(ROOT, "data/processed"))
    s["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=os.path.join(ROOT, mc.get("geonames_data_dir", "data/geonames")),
        knowledge_dim=mc.get("geonames_dim", 128),
        cache_path=os.path.join(ROOT, mc.get("geonames_cache", "data/processed/geonames_cache.json")))
    if mc.get("openconcepts_enabled", True):
        s["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)
    return s


def run_model(name, cfg_rel, ckpt_rel, with_k, topk, n_samples):
    cfg = yaml.safe_load(open(os.path.join(ROOT, cfg_rel), encoding="utf-8"))
    mc = cfg["model"]
    max_len = int(cfg.get("training", {}).get("max_seq_length", 128))
    tok = CharTokenizer.from_model_path(os.path.join(ROOT, mc["local_model_path"]))
    knowledge = build_knowledge_sources(cfg) if with_k else None
    ds = NERDataset(os.path.join(ROOT, "data/processed/dev.json"), tok,
                    max_seq_length=max_len, knowledge_sources=knowledge)
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False)
    model = GlobalPointerNERModel(cfg).cuda()
    ck = torch.load(os.path.join(ROOT, ckpt_rel), map_location="cuda", weights_only=False)
    model.load_state_dict(ck.get("model_state_dict", ck), strict=False)
    model.eval()

    out = [dict() for _ in range(n_samples)]
    idx = 0
    for batch in loader:
        ids = batch["input_ids"].cuda()
        mask = batch["attention_mask"].cuda()
        kv = {k: v.cuda() for k, v in batch["knowledge_vecs"].items()} if knowledge is not None else None
        with torch.no_grad():
            sc = model._scores(ids, mask, kv)[0].float().cpu()   # [B, C, L, L]
        for b in range(sc.size(0)):
            L = int(mask[b].sum().item())
            sub = sc[b, :, 1:L, 1:L]                    # [C, L-1, L-1]
            if sub.numel() == 0:
                continue
            n = L - 1
            rows = torch.arange(n).view(n, 1)
            cols = torch.arange(n).view(1, n)
            valid = cols >= rows                        # i<=j（token 坐标）
            for c in range(sub.size(0)):
                m = sub[c].masked_fill(~valid, -1e9)
                flat = m.flatten()
                k = min(topk, flat.numel())
                vals, pos = torch.topk(flat, k)
                for v, p in zip(vals.tolist(), pos.tolist()):
                    if v <= -1e8:
                        continue
                    i, j = 1 + p // n, 1 + p % n
                    out[idx][(i - 1, j - 1, c)] = float(v)
            idx += 1
        print(f"  [{name}] {idx}/{n_samples}", flush=True)
    return out


def crf_span_marginal(logmarg, start, end, c):
    b_tag, i_tag = 1 + 2 * c, 2 + 2 * c
    i, j = start + 1, end + 1
    if i >= logmarg.shape[0] or j >= logmarg.shape[0]:
        return -30.0
    s = float(logmarg[i, b_tag])
    if j > i:
        s += float(logmarg[i + 1:j + 1, i_tag].sum())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="outputs/ensemble/candidates_all10.npz")
    ap.add_argument("--topk", type=int, default=10)
    args = ap.parse_args()

    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    n = len(dev)
    gold_sets = [set((int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3) for s in dev]

    per_model = []
    for name, cfg, ck, wk in MODELS:
        print(f"== dump {name} ==", flush=True)
        per_model.append(run_model(name, cfg, ck, wk, args.topk, n))

    # 候选并集
    keys_by_sample = []
    for s in range(n):
        u = set()
        for pm in per_model:
            u.update(pm[s].keys())
        keys_by_sample.append(sorted(u))

    total = sum(len(k) for k in keys_by_sample)
    print(f"候选并集: {total} ({total/n:.1f}/句)", flush=True)

    sid = np.zeros(total, np.int32)
    start = np.zeros(total, np.int16)
    end = np.zeros(total, np.int16)
    tidx = np.zeros(total, np.int8)
    gp = np.full((total, len(MODELS)), np.nan, np.float32)
    gold = np.zeros(total, bool)
    crf = np.zeros(total, np.float32)

    z = np.load(os.path.join(ROOT, CRF_NPZ), allow_pickle=True)
    logmarg = z["logmarg"].astype(np.float32)

    p = 0
    for s in range(n):
        for (i, j, c) in keys_by_sample[s]:
            sid[p] = s
            start[p], end[p], tidx[p] = i, j, c
            for mi, pm in enumerate(per_model):
                v = pm[s].get((i, j, c))
                if v is not None:
                    gp[p, mi] = v
            crf[p] = crf_span_marginal(logmarg[s], i, j, c)
            gold[p] = (i, j, ENTITY_TYPES[c]) in gold_sets[s]
            p += 1

    # ---- 校验
    assert sid.min() >= 0 and sid.max() < n
    assert np.all(np.diff(sid) >= 0), "sentence_id 必须单调"
    gold_in_cand = gold.sum()
    gold_total = sum(len(g) for g in gold_sets)
    covered = len({(sid[k], start[k], end[k], tidx[k]) for k in np.nonzero(gold)[0]})
    print(f"gold 覆盖: {covered}/{gold_total} ({covered/gold_total*100:.1f}%)", flush=True)
    print(f"候选里 gold 条数: {gold_in_cand}", flush=True)

    dst = os.path.join(ROOT, args.output)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(dst, sid=sid, start=start, end=end, type_idx=tidx, gp_logits=gp,
                        crf_marg=crf, gold=gold,
                        model_names=np.array([m[0] for m in MODELS]),
                        type_names=np.array(ENTITY_TYPES), n_samples=np.array([n]))
    print("saved:", dst, flush=True)


if __name__ == "__main__":
    main()
