# -*- coding: utf-8 -*-
"""GP 鍊欓€夊垎鏁板鍑猴紙杞瀺鍚堢敤锛?

瀵规瘡涓牱鏈鍑?GlobalPointer 鐨?(start, end, type, logit) 鍊欓€夈€?
鍊欓€夎繃婊わ細logit > --floor锛堥粯璁?0.0锛屽嵆 sigmoid>0.5锛夛紝
姣忔牱鏈瘡绫诲瀷鏈€澶氫繚鐣?--topk 涓€?

杈撳嚭 JSON锛堢揣鍑戞牸寮忥級锛?
{
  "checkpoint": "...", "config": "...", "with_knowledge": true,
  "floor": 0.0, "topk": 8,
  "samples": [ [[start,end,type,logit], ...], ... ]   # 涓?dev.json 椤哄簭涓€鑷?
}

鐢ㄦ硶锛?
  python scripts/score_dump_gp.py --config config\\config_large_globalpointer_full5_w03.yaml ^
      --checkpoint outputs\\gp_char\\seed42_full5_w03\\best_model.pt ^
      --with-knowledge --output outputs\\gp_char\\scores_gp_w03_seed42.json
"""
import argparse
import json
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.global_pointer_ner import GlobalPointerNERModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTITY_TYPES = list(NERDataset.ENTITY2ID.keys())   # 椤哄簭 = GP head 椤哄簭锛坔ead c -> 绫诲瀷 id c+1锛?


def build_knowledge_sources(config):
    """涓?evaluate_globalpointer.py 涓€鑷村湴鏋勫缓鐭ヨ瘑婧愶紙缂烘枃浠惰嚜鍔ㄨ烦杩囷級"""
    from src.knowledge import (
        WordVectorKnowledge, HowNetKnowledge, GazetteerKnowledge,
        GeoNamesKnowledge, OpenConceptsKnowledge,
    )
    mc = config["model"]
    sources = {}
    embed_path = mc.get("word_embed_path", "")
    if embed_path and os.path.exists(os.path.join(ROOT, embed_path)):
        sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
            os.path.join(ROOT, "data/processed"), embedding_path=os.path.join(ROOT, embed_path),
            embedding_dim=mc.get("word_embed_dim", 300))
    sources["hownet"] = HowNetKnowledge.build_from_train_file(
        os.path.join(ROOT, "data/processed"),
        max_sememe_vocab=mc.get("max_sememe_vocab", 5000),
        sememe_dim=mc.get("sememe_dim", 64))
    sources["gazetteer"] = GazetteerKnowledge.build_from_train_file(os.path.join(ROOT, "data/processed"))
    sources["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=os.path.join(ROOT, mc.get("geonames_data_dir", "data/geonames")),
        knowledge_dim=mc.get("geonames_dim", 128),
        cache_path=os.path.join(ROOT, mc.get("geonames_cache", "data/processed/geonames_cache.json")))
    if mc.get("openconcepts_enabled", True):
        sources["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)
    return sources


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--with-knowledge", action="store_true")
    ap.add_argument("--floor", type=float, default=None, help="logit 下限；None 表示仅按 topk 截断")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    cfg_path = os.path.join(ROOT, args.config) if not os.path.isabs(args.config) else args.config
    config = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    mc = config["model"]
    max_len = int(config.get("training", {}).get("max_seq_length", 128))

    tokenizer = CharTokenizer.from_model_path(os.path.join(ROOT, mc["local_model_path"]))
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    ds = NERDataset(os.path.join(ROOT, "data/processed/dev.json"), tokenizer,
                    max_seq_length=max_len)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    knowledge = build_knowledge_sources(config) if args.with_knowledge else None

    model = GlobalPointerNERModel(config).cuda()
    ckpt = torch.load(os.path.join(ROOT, args.checkpoint) if not os.path.isabs(args.checkpoint) else args.checkpoint,
                      map_location="cuda", weights_only=False)
    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()

    out = []
    for batch in loader:
        ids = batch["input_ids"].cuda()
        mask = batch["attention_mask"].cuda()
        kv = None
        if knowledge is not None and "knowledge_vecs" in batch:
            kv = {k: v.cuda() for k, v in batch["knowledge_vecs"].items()}
        with torch.no_grad():
            scores = model._scores(ids, mask, kv)[0]   # [B, C, L, L] logits
        scores = scores.float().cpu()
        for b in range(scores.size(0)):
            cand = []
            valid_len = int(mask[b].sum().item())
            for c, tname in enumerate(ENTITY_TYPES):
                sc = scores[b, c]
                idx = (sc > args.floor).nonzero(as_tuple=False) if args.floor is not None else (sc > -1e9).nonzero(as_tuple=False)
                idx = idx[(idx[:, 0] >= 1) & (idx[:, 1] < valid_len) & (idx[:, 0] <= idx[:, 1])]
                if idx.numel() == 0:
                    continue
                vals = sc[idx[:, 0], idx[:, 1]]
                order = torch.argsort(vals, descending=True)[: args.topk]
                for o in order.tolist():
                    i, j = int(idx[o, 0]), int(idx[o, 1])
                    if j < i:
                        continue
                    cand.append([i, j, c, round(float(vals[o]), 5)])
            out.append(cand)

    payload = {
        "checkpoint": args.checkpoint,
        "config": args.config,
        "with_knowledge": bool(args.with_knowledge),
        "floor": args.floor,
        "topk": args.topk,
        "entity_types": ENTITY_TYPES,
        "n_samples": len(out),
        "samples": out,
    }
    dst = os.path.join(ROOT, args.output) if not os.path.isabs(args.output) else args.output
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(payload, open(dst, "w", encoding="utf-8"), ensure_ascii=False)
    n_cand = sum(len(s) for s in out)
    print(f"done: {len(out)} samples, {n_cand} candidates ({n_cand / max(len(out),1):.1f}/sample) -> {dst}", flush=True)


if __name__ == "__main__":
    main()


