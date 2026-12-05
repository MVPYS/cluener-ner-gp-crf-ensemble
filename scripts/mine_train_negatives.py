# -*- coding: utf-8 -*-
"""从 train 挖高共识负例（用于硬负例/标注策略蒸馏）

3 个模型（clean_s42 / w03_s42 / base_s42）对 train 全量推理，
取 3 个模型都预测（logit>=0）但 gold 中不存在的 span 作为负例。
输出 JSON: {"negatives": {"<sample_idx>": [[start,end,type], ...]}, "meta": {...}}

注意：必须用 train 挖、dev 只做评估，避免泄漏。

用法：
  python scripts/mine_train_negatives.py --output outputs/ensemble/train_hard_negatives.json
"""
import argparse
import json
import os
import sys

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.global_pointer_ner import GlobalPointerNERModel

ENTITY_TYPES = list(NERDataset.ENTITY2ID.keys())

MODELS = [
    ("clean_s42", "config/config_large_globalpointer.yaml", "outputs/gp_char/seed42/best_model.pt", False),
    ("w03_s42", "config/config_large_globalpointer_full5_w03.yaml", "outputs/gp_char/seed42_full5_w03/best_model.pt", True),
    ("base_s42", "config/config_large_globalpointer_full5_w03_base.yaml", "outputs/gp_char/seed42_base_w03/best_model.pt", True),
]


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


def predict(model, cfg, loader, with_k, n):
    out = [set() for _ in range(n)]
    idx = 0
    for batch in loader:
        ids = batch["input_ids"].cuda()
        mask = batch["attention_mask"].cuda()
        kv = {k: v.cuda() for k, v in batch["knowledge_vecs"].items()} if with_k else None
        with torch.no_grad():
            sc = model._scores(ids, mask, kv)[0].float().cpu()
        for b in range(sc.size(0)):
            L = int(mask[b].sum().item())
            s = sc[b]
            for c in range(s.size(0)):
                m = s[c][1:L, 1:L].clone()
                n_ = L - 1
                rows = torch.arange(n_).view(n_, 1)
                cols = torch.arange(n_).view(1, n_)
                m = m.masked_fill(cols < rows, -1e9)
                hits = (m >= 0).nonzero(as_tuple=False)
                for i, j in hits.tolist():
                    out[idx].add((i, j, c))
            idx += 1
        print(f"  {idx}/{n}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="outputs/ensemble/train_hard_negatives.json")
    ap.add_argument("--min-annot-rate", type=float, default=0.2,
                    help="surface form 在 train 中的标注率上限，高于它视为口径噪声并剔除")
    args = ap.parse_args()

    train = json.load(open(os.path.join(ROOT, "data/processed/train.json"), encoding="utf-8"))
    n = len(train)
    gold = [set((int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3) for s in train]
    print("train", n, flush=True)

    per_model = []
    for name, cfg_rel, ck, with_k in MODELS:
        cfg = yaml.safe_load(open(os.path.join(ROOT, cfg_rel), encoding="utf-8"))
        max_len = int(cfg.get("training", {}).get("max_seq_length", 128))
        tok = CharTokenizer.from_model_path(os.path.join(ROOT, cfg["model"]["local_model_path"]))
        ks = build_knowledge_sources(cfg) if with_k else None
        ds = NERDataset(os.path.join(ROOT, "data/processed/train.json"), tok,
                        max_seq_length=max_len, knowledge_sources=ks)
        loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False)
        model = GlobalPointerNERModel(cfg).cuda()
        ckpt = torch.load(os.path.join(ROOT, ck), map_location="cuda", weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        model.eval()
        print("== predict", name, flush=True)
        preds = predict(model, cfg, loader, ks is not None, n)
        per_model.append(preds)
        del model
        torch.cuda.empty_cache()

    # ---- surface form 标注率（决定哪些负例可学、哪些是掷硬币噪声）
    occ_total = {}
    occ_gold = {}
    for s, sample in enumerate(train):
        text = sample["text"]
        gold_surfaces = {}
        for (a, b, t) in gold[s]:
            surface = text[a:b + 1]
            gold_surfaces[surface] = gold_surfaces.get(surface, 0) + 1
        # 统计所有 gold surface 在本句出现次数（近似：字符串计数）
        for surface, cnt in gold_surfaces.items():
            occ_gold[surface] = occ_gold.get(surface, 0) + cnt
            occ_total[surface] = occ_total.get(surface, 0) + max(cnt, text.count(surface))

    raw_total = 0
    negatives = {}
    dropped = 0
    for s in range(n):
        common = per_model[0][s] & per_model[1][s] & per_model[2][s]
        kept = []
        for (i, j, c) in common:
            tname = ENTITY_TYPES[c]
            if (i, j, tname) in gold[s]:
                continue
            raw_total += 1
            surface = train[s]["text"][i:j + 1]
            k = occ_gold.get(surface, 0)
            N = occ_total.get(surface, 0) or max(1, sum(tx["text"].count(surface) for tx in train))
            rate = k / max(N, 1)
            if rate > args.min_annot_rate:
                dropped += 1
                continue
            kept.append((i, j, tname))
        if kept:
            negatives[str(s)] = [[int(a), int(b), t] for a, b, t in sorted(kept)]

    total = sum(len(v) for v in negatives.values())
    print(f"共识负例: 原始 {raw_total} 条 → 标注率过滤后 {total} 条 "
          f"(剔除 {dropped} 条, {dropped/max(raw_total,1)*100:.1f}%)，覆盖样本 {len(negatives)}", flush=True)

    dst = os.path.join(ROOT, args.output)
    json.dump({"negatives": negatives,
               "meta": {"models": [m[0] for m in MODELS],
                        "rule": "all 3 models logit>=0, not in gold, surface annot-rate <= threshold",
                        "annot_rate_threshold": args.min_annot_rate,
                        "raw_total": raw_total, "dropped": dropped,
                        "n": n, "total": total}},
              open(dst, "w", encoding="utf-8"), ensure_ascii=False)
    print("saved:", dst, flush=True)


if __name__ == "__main__":
    main()
