# -*- coding: utf-8 -*-
"""生成 CLUENER 线上提交文件：clean4 GP + ELECTRA GP（+CRF）投票 + 票数压平

用法：
  python scripts/make_submission_ensemble.py \
    --gp-members configs... --crf-config ... --gp-k 2.75 --crf-w 1 \
    --out outputs/submission/candidate_a_clean4_electra.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.global_pointer_ner import GlobalPointerNERModel
from src.model.ner_model import NERModel
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluate_crf_three_metrics import tags_to_spans

GP_MEMBERS = [
    ("config/config_large_globalpointer.yaml", "outputs/gp_char/seed42/best_model.pt", False),
    ("config/config_large_globalpointer.yaml", "outputs/gp_char/seed43/best_model.pt", False),
    ("config/config_large_globalpointer.yaml", "outputs/gp_char/seed44/best_model.pt", False),
    ("config/config_large_globalpointer.yaml", "outputs/gp_char/seed45/best_model.pt", False),
    ("config/config_large_globalpointer_electra_w03.yaml", "outputs/gp_char/electra_w03/best_model.pt", True),
]
CRF_CFG = "config/config_large_clean_crf.yaml"
CRF_CKPT = "outputs/crf_char/seed42/best_model.pt"
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def build_knowledge(config):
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
        os.path.join(ROOT, "data/processed"), max_sememe_vocab=mc.get("max_sememe_vocab", 5000),
        sememe_dim=mc.get("sememe_dim", 64))
    s["gazetteer"] = GazetteerKnowledge.build_from_train_file(os.path.join(ROOT, "data/processed"))
    s["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=os.path.join(ROOT, mc.get("geonames_data_dir", "data/geonames")),
        knowledge_dim=mc.get("geonames_dim", 128),
        cache_path=os.path.join(ROOT, mc.get("geonames_cache", "data/processed/geonames_cache.json")))
    if mc.get("openconcepts_enabled", True):
        s["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gp-k", type=float, default=2.75)
    ap.add_argument("--crf-w", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--members", nargs="+", default=None,
                    help="GP 成员，形如 config::ckpt::1（1=需要知识向量）")
    args = ap.parse_args()

    # 读取测试集（JSONL: id + text）
    items = []
    with open(os.path.join(ROOT, "data/raw/test.json"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                items.append((int(o["id"]), o["text"]))
    texts = [t for _, t in items]
    tmp = os.path.join(ROOT, "data/processed/_test_submission.json")
    json.dump([{"text": t, "entities": []} for t in texts], open(tmp, "w", encoding="utf-8"),
              ensure_ascii=False)
    print(f"测试集 {len(texts)} 条", flush=True)

    members = GP_MEMBERS
    if args.members:
        members = []
        for spec in args.members:
            cfg_rel, ckpt_rel, flag = spec.split("::")
            members.append((cfg_rel, ckpt_rel, bool(int(flag))))
        print(f"使用 {len(members)} 个 GP 成员", flush=True)

    preds_per_model = []
    for cfg_rel, ckpt_rel, with_k in members:
        cfg = yaml.safe_load(open(os.path.join(ROOT, cfg_rel), encoding="utf-8"))
        max_len = int(cfg["training"]["max_seq_length"])
        tok = CharTokenizer.from_model_path(os.path.join(ROOT, cfg["model"]["local_model_path"]))
        ks = build_knowledge(cfg) if with_k else None
        ds = NERDataset(tmp, tok, max_seq_length=max_len, knowledge_sources=ks)
        loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, collate_fn=ds.collate_fn)
        model = GlobalPointerNERModel(cfg).cuda()
        ck = torch.load(os.path.join(ROOT, ckpt_rel), map_location="cuda", weights_only=False)
        model.load_state_dict(ck.get("model_state_dict", ck), strict=False)
        model.eval()
        spans_all = []
        for batch in loader:
            ids = batch["input_ids"].cuda()
            mask = batch["attention_mask"].cuda()
            kv = {k: v.cuda() for k, v in batch["knowledge_vecs"].items()} if ks is not None else None
            with torch.no_grad():
                sc = model._scores(ids, mask, kv)[0]
            for b in range(sc.size(0)):
                spans_all.append({(int(s), int(e), t) for (s, e, t)
                                  in model.decode(sc[b:b + 1], mask[b], threshold=0.0)})
        preds_per_model.append(spans_all)
        print(f"  GP 成员完成: {os.path.basename(os.path.dirname(ckpt_rel))}", flush=True)
        del model
        torch.cuda.empty_cache()

    # CRF
    crf_cfg = yaml.safe_load(open(os.path.join(ROOT, CRF_CFG), encoding="utf-8"))
    tok = CharTokenizer.from_model_path(os.path.join(ROOT, crf_cfg["model"]["local_model_path"]))
    ds = NERDataset(tmp, tok, max_seq_length=int(crf_cfg["training"]["max_seq_length"]))
    loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False, collate_fn=ds.collate_fn)
    crf = NERModel(crf_cfg).cuda()
    ck = torch.load(os.path.join(ROOT, CRF_CKPT), map_location="cuda", weights_only=False)
    crf.load_state_dict(ck["model_state_dict"], strict=False)
    crf.eval()
    crf_spans = []
    for batch in loader:
        ids = batch["input_ids"].cuda()
        mask = batch["attention_mask"].cuda()
        with torch.no_grad():
            out = crf(input_ids=ids, attention_mask=mask)
        for b in range(ids.size(0)):
            L = int(mask[b].sum().item())
            crf_spans.append(set(tags_to_spans(out["predictions"][b].tolist(), L)))
    print("  CRF 成员完成", flush=True)

    def tk(t):
        return TYPES.index(t) if t in TYPES else 99

    n_ent = 0
    dst = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fo:
        for i, (sid, text) in enumerate(items):
            votes = defaultdict(int)
            for spans in preds_per_model:
                for sp in spans[i]:
                    votes[sp] += 1
            for sp in crf_spans[i]:
                votes[sp] += args.crf_w
            kept = {sp for sp, c in votes.items() if c >= args.gp_k}
            flat, used = [], set()
            for (a, b, t) in sorted(kept, key=lambda x: (-votes[x], -(x[1] - x[0]), x[0], tk(x[2]))):
                if any(x in used for x in range(a, b + 1)):
                    continue
                flat.append((a, b, t))
                used.update(range(a, b + 1))
            label = {}
            for (a, b, t) in sorted(flat, key=lambda x: (x[2], x[0])):
                ent = text[a:b + 1]
                label.setdefault(t, {}).setdefault(ent, []).append([int(a), int(b)])
                n_ent += 1
            fo.write(json.dumps({"id": sid, "label": label}, ensure_ascii=False) + "\n")
    os.remove(tmp)
    print(f"提交文件: {args.out}（{len(items)} 行 / {n_ent} 实体，k={args.gp_k}, crf_w={args.crf_w}）")


if __name__ == "__main__":
    main()
