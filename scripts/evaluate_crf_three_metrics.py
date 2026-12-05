# -*- coding: utf-8 -*-
"""CRF checkpoint 三口径评估：dev strict micro / 官方宏平均 / 官方 test 风格

用法：
  python scripts/evaluate_crf_three_metrics.py --config config\\config_large_clean_crf_fp32.yaml ^
      --checkpoint outputs\\crf_char\\seed42_fp32\\best_model.pt --output outputs\\crf_char\\crf_fp32_three.json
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
from src.model.ner_model import NERModel

TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def tags_to_spans(tags, length):
    """BIO tag 序列 -> 字符坐标 span；tag: 0=O, 2e-1=B, 2e=I"""
    ents = []
    p = 1
    while p < length - 1:
        t = int(tags[p])
        if t > 0 and t % 2 == 1:
            eid = (t + 1) // 2
            q = p + 1
            while q < length - 1 and int(tags[q]) == 2 * eid:
                q += 1
            if 1 <= eid <= 10:
                ents.append((p - 1, q - 2, TYPES[eid - 1]))
            p = q
        else:
            p += 1
    return set(ents)


def f1(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return 2 * p * r / max(p + r, 1e-9), p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    config = yaml.safe_load(open(os.path.join(ROOT, args.config), encoding="utf-8"))
    mc = config["model"]
    max_len = int(config["training"]["max_seq_length"])
    tok = CharTokenizer.from_model_path(os.path.join(ROOT, mc["local_model_path"]))
    ds = NERDataset(os.path.join(ROOT, "data/processed/dev.json"), tok, max_seq_length=max_len)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                         collate_fn=ds.collate_fn)

    model = NERModel(config).cuda()
    ck = torch.load(os.path.join(ROOT, args.checkpoint), map_location="cuda", weights_only=False)
    missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=False)
    print(f"load: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.eval()

    texts = [s["text"] for s in json.load(open(os.path.join(ROOT, "data/processed/dev.json"),
                                                encoding="utf-8"))]
    gold = [{(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3}
            for s in json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))]

    preds = []
    pos = 0
    for batch in loader:
        ids = batch["input_ids"].cuda()
        mask = batch["attention_mask"].cuda()
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask)
        tags = out["predictions"]
        for b in range(ids.size(0)):
            L = int(mask[b].sum().item())
            preds.append(tags_to_spans(tags[b].tolist(), L))
            pos += 1
        print(f"  {pos}/{len(ds)}", flush=True)

    # 1) dev strict micro
    tp = fp = fn = 0
    for p_, g_ in zip(preds, gold):
        tp += len(p_ & g_)
        fp += len(p_ - g_)
        fn += len(g_ - p_)
    micro = f1(tp, fp, fn)

    # 2) 官方宏平均（逐类型 F1 平均）
    per = {t: [0, 0, 0] for t in TYPES}
    for p_, g_ in zip(preds, gold):
        for e in p_ & g_:
            per[e[2]][0] += 1
        for e in p_ - g_:
            per[e[2]][1] += 1
        for e in g_ - p_:
            per[e[2]][2] += 1
    macro = sum(f1(*per[t])[0] for t in TYPES) / len(TYPES)

    # 3) 官方 test 风格（字符串+类型、句内去重、逐类型宏平均）
    per_s = {t: [0, 0, 0] for t in TYPES}
    for i, (p_, g_) in enumerate(zip(preds, gold)):
        text = texts[i]
        ps = {(text[a:b + 1], t) for (a, b, t) in p_}
        gs = {(text[a:b + 1], t) for (a, b, t) in g_}
        for e in ps & gs:
            per_s[e[1]][0] += 1
        for e in ps - gs:
            per_s[e[1]][1] += 1
        for e in gs - ps:
            per_s[e[1]][2] += 1
    test_macro = sum(f1(*per_s[t])[0] for t in TYPES) / len(TYPES)

    print(f"\ndev strict micro : F1={micro[0]:.4f} P={micro[1]:.4f} R={micro[2]:.4f} (TP={tp} FP={fp} FN={fn})")
    print(f"官方 macro       : {macro:.4f}")
    print(f"官方 test(macro) : {test_macro:.4f}")

    json.dump({"config": args.config, "checkpoint": args.checkpoint,
               "dev_strict_micro": round(micro[0], 4), "dev_p": round(micro[1], 4),
               "dev_r": round(micro[2], 4), "official_macro": round(macro, 4),
               "official_test_macro": round(test_macro, 4),
               "tp": tp, "fp": fp, "fn": fn},
              open(os.path.join(ROOT, args.output), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("saved:", args.output)


if __name__ == "__main__":
    main()
