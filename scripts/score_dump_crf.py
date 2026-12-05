# -*- coding: utf-8 -*-
"""CRF token 杈归檯鍒嗘暟瀵煎嚭锛堣蒋铻嶅悎鐢級

瀵?dev 姣忔潯鏍锋湰鍋氫竴娆?BiLSTM/Linear+CRF 鍓嶅悜 + forward-backward锛?瀵煎嚭姣忎釜 token 鍦?21 涓?BIO 鏍囩涓婄殑 log 鍚庨獙锛坙og marginal锛夈€?杞瀺鍚堟椂锛屽€欓€夊疄浣?(i, j, type) 鐨?CRF 鍒嗘暟 =
    logp[B_type @ i] + 危_{k=i+1..j} logp[I_type @ k]

杈撳嚭 .npz锛?    logmarg: [N, 128, 21] float16锛坧adding 浣嶇疆涓?0锛?    lengths: [N] int
    tags: ["O","B-address","I-address", ...]

鐢ㄦ硶锛?    python scripts/score_dump_crf.py --config config\\config_large_clean_crf.yaml ^
        --checkpoint outputs\\crf_char\\seed42\\best_model.pt --output outputs\\crf_char\\scores_crf_clean_seed42.npz
"""
import argparse
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.char_tokenizer import CharTokenizer
from src.data.dataset import NERDataset
from src.model.ner_model import NERModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tag_names():
    names = ["O"]
    for t in NERDataset.ENTITY2ID:
        names.append(f"B-{t}")
        names.append(f"I-{t}")
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    config = yaml.safe_load(open(os.path.join(ROOT, args.config), encoding="utf-8"))
    mc = config["model"]
    max_len = int(config.get("training", {}).get("max_seq_length", 128))

    tok = CharTokenizer.from_model_path(os.path.join(ROOT, mc["local_model_path"]))
    ds = NERDataset(os.path.join(ROOT, "data/processed/dev.json"), tok, max_seq_length=max_len)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    model = NERModel(config).cuda()
    ck = torch.load(os.path.join(ROOT, args.checkpoint), map_location="cuda", weights_only=False)
    model.load_state_dict(ck.get("model_state_dict", ck), strict=False)
    model.eval()

    crf = model.crf
    trans = crf.transitions.detach()
    if hasattr(crf, "bio_constraint"):
        trans = trans + crf.bio_constraint
    start = crf.start_transitions.detach()
    if hasattr(crf, "start_constraint"):
        start = start + crf.start_constraint
    end = crf.end_transitions.detach()
    if hasattr(crf, "end_constraint"):
        end = end + crf.end_constraint

    out = np.zeros((len(ds), max_len, 21), dtype=np.float16)
    lengths = np.zeros((len(ds),), dtype=np.int32)
    idx = 0
    for batch in loader:
        ids = batch["input_ids"].cuda()
        mask = batch["attention_mask"].cuda()
        with torch.no_grad():
            hidden = model.encoder(ids, mask)
            emissions = model.classifier(model._encode_sequence(hidden, mask))
            em = torch.log_softmax(emissions.float(), dim=-1)     # [B, L, 21]
        B, L, T = em.shape
        for b in range(B):
            n = int(mask[b].sum().item())
            e = em[b, :n]                                        # [n, T]
            al = torch.empty(n, T, device=e.device)
            al[0] = start + e[0]
            for t in range(1, n):
                al[t] = e[t] + torch.logsumexp(al[t - 1].unsqueeze(1) + trans, dim=0)
            be = torch.empty(n, T, device=e.device)
            be[n - 1] = end
            for t in range(n - 2, -1, -1):
                be[t] = torch.logsumexp(trans + e[t + 1].unsqueeze(0) + be[t + 1].unsqueeze(0), dim=1)
            logz = torch.logsumexp(al[n - 1] + end, dim=0)
            marg = al + be - logz
            out[idx, :n] = marg.cpu().numpy().astype(np.float16)
            lengths[idx] = n
            idx += 1
        print(f"  {idx}/{len(ds)}", flush=True)

    dst = os.path.join(ROOT, args.output)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savez_compressed(dst, logmarg=out, lengths=lengths, tags=np.array(tag_names()))
    print(f"done: {idx} samples -> {dst}", flush=True)


if __name__ == "__main__":
    main()

