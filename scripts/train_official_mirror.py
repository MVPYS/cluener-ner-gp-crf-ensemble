# -*- coding: utf-8 -*-
"""官方 tf 基线 1:1 镜像训练 + dev 评估 + test 提交导出

配方（对照 run_classifier_roberta_wwm_large.sh / optimization.py）：
  lr 2e-5 单组, AdamW(betas 0.9/0.999, eps 1e-6, wd 0.01 排除 bias/LayerNorm),
  线性 warmup 0.1 + 线性衰减, grad clip 1.0, fp32, 4 epochs, 无早停, 取最终 checkpoint。
本地偏差（记录在案）：
  - 有效 batch 32 = micro 8 × 累积 4（8GB 显存限制；无 BN，数值近似等价）
  - seed 42（官方 TF 脚本未固定种子）
  - CRF 转移矩阵初始化小幅随机（tf.contrib.crf 内部初始化不可考）

用法：
  python scripts/train_official_mirror.py --smoke     # 冒烟
  python scripts/train_official_mirror.py             # 训练+评估+导出
  python scripts/train_official_mirror.py --eval-only # 仅评估/导出
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
import math
import argparse
import zipfile
import hashlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.data import Dataset, DataLoader

from src.data.char_tokenizer import CharTokenizer
from src.model.official_mirror import (OfficialMirrorModel, BMES_LABELS, LABEL2ID,
                                       spans_to_bmes, TYPES)

MODEL_PATH = os.path.join(BASE, "data/models/chinese-roberta-wwm-ext-large")
OUT_DIR = os.path.join(BASE, "outputs/official_tf_mirror")
MAX_LEN = 128
MICRO_BS = 8
ACCUM = 4          # 有效 batch 32
EPOCHS = 4
LR = 2e-5
SEED = 42


class BMESDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.samples = json.load(open(path, encoding="utf-8"))
        self.tok = tokenizer

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        text = s["text"]
        enc = self.tok(text, max_length=MAX_LEN, padding="max_length",
                       truncation=True, return_tensors="pt")
        tags = spans_to_bmes(len(text), [tuple(e) for e in s.get("entities", [])])
        labels = [0] * MAX_LEN
        for pos, tag in enumerate(tags[:MAX_LEN - 2]):
            labels[pos + 1] = LABEL2ID[tag]
        return {"input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(labels, dtype=torch.long),
                "text": text}


def collate(batch):
    return {k: (torch.stack([b[k] for b in batch]) if k != "text" else [b["text"] for b in batch])
            for k in batch[0]}


def build_optimizer(model):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if ("bias" in n or "LayerNorm" in n or "layer_norm" in n) else decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=LR, betas=(0.9, 0.999), eps=1e-6)


def evaluate(model, loader, device, texts_gold=None):
    model.eval()
    preds = []
    with torch.no_grad():
        for b in loader:
            ids = b["input_ids"].to(device)
            am = b["attention_mask"].to(device)
            for j, text in enumerate(b["text"]):
                n = min(len(text), MAX_LEN - 2)
                logits = model(ids[j:j+1], am[j:j+1])["logits"]
                tag_ids = logits[0, 1:1+n].argmax(-1).tolist()
                from src.model.official_mirror import bmes_to_spans
                preds.append(bmes_to_spans([BMES_LABELS[t] for t in tag_ids]))
    return preds


def three_metrics(preds, gold, texts):
    def counts(mode):
        per = {t: [0, 0, 0] for t in TYPES}
        for ps, gs, tx in zip(preds, gold, texts):
            if mode == "str":
                p_ = {(tx[a:b+1], t) for a, b, t in ps}
                g_ = {(tx[a:b+1], t) for a, b, t in gs}
                ti = 1
            else:
                p_, g_, ti = set(ps), set(gs), 2
            for e in p_ & g_: per[e[ti]][0] += 1
            for e in p_ - g_: per[e[ti]][1] += 1
            for e in g_ - p_: per[e[ti]][2] += 1
        tp = sum(v[0] for v in per.values()); fp = sum(v[1] for v in per.values()); fn = sum(v[2] for v in per.values())
        p = tp / max(tp+fp, 1); r = tp / max(tp+fn, 1)
        micro = 2*p*r/max(p+r, 1e-9)
        f1s = []
        for t in TYPES:
            a, b2, c = per[t]
            pp = a/max(a+b2, 1); rr = a/max(a+c, 1)
            f1s.append(2*pp*rr/max(pp+rr, 1e-9))
        return micro, sum(f1s)/len(f1s), tp, fp, fn
    mi, ma, tp, fp, fn = counts("span")
    smi, sma, *_ = counts("str")
    return {"dev_strict_micro": round(mi, 4), "dev_p": round(tp/max(tp+fp,1), 4),
            "dev_r": round(tp/max(tp+fn,1), 4), "official_macro": round(ma, 4),
            "official_string_micro": round(smi, 4), "official_test_macro": round(sma, 4),
            "tp": tp, "fp": fp, "fn": fn}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(OUT_DIR, exist_ok=True)
    tok = CharTokenizer.from_model_path(MODEL_PATH)
    train_ds = BMESDataset(os.path.join(BASE, "data/processed/train.json"), tok)
    dev_samples = json.load(open(os.path.join(BASE, "data/processed/dev.json"), encoding="utf-8"))
    dev_texts = [s["text"] for s in dev_samples]
    dev_gold = [{tuple(e) for e in s["entities"]} for s in dev_samples]
    dev_ds = BMESDataset(os.path.join(BASE, "data/processed/dev.json"), tok)
    dev_loader = DataLoader(dev_ds, batch_size=16, collate_fn=collate)

    model = OfficialMirrorModel(MODEL_PATH).to(device)
    ck_path = os.path.join(OUT_DIR, "final_model.pt")

    if args.smoke:
        loader = DataLoader(train_ds, batch_size=MICRO_BS, collate_fn=collate, shuffle=True)
        b = next(iter(loader))
        out = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["labels"].to(device))
        out["loss"].backward()
        gnorm = sum(p.grad.norm().item()**2 for p in model.parameters() if p.grad is not None)**0.5
        spans = model.predict_spans(b["input_ids"][:1].to(device), b["attention_mask"][:1].to(device), len(b["text"][0]))
        print(f"SMOKE_OK loss={out['loss'].item():.3f} gnorm={gnorm:.2f} logits={tuple(out['logits'].shape)} spans0={spans[:3]}")
        return

    if not args.eval_only:
        loader = DataLoader(train_ds, batch_size=MICRO_BS, collate_fn=collate, shuffle=True)
        opt = build_optimizer(model)
        steps_per_epoch = math.ceil(len(loader) / ACCUM)
        total_steps = steps_per_epoch * EPOCHS
        warmup = int(total_steps * 0.1)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: s / max(warmup, 1) if s < warmup else max(0.0, (total_steps - s) / max(total_steps - warmup, 1)))
        step = 0
        start_ep = 0
        last_path = os.path.join(OUT_DIR, "last_state.pt")
        if args.resume and os.path.exists(last_path):
            st = torch.load(last_path, map_location="cpu")
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            step = st["step"]
            start_ep = st["epoch"] + 1
            print(f"resumed from epoch {start_ep}, step {step}", flush=True)
        model.train()
        for ep in range(start_ep, EPOCHS):
            run_loss = 0.0
            opt.zero_grad()
            for bi, b in enumerate(loader):
                out = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["labels"].to(device))
                (out["loss"] / ACCUM).backward()
                run_loss += out["loss"].item()
                if (bi + 1) % ACCUM == 0 or bi + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step(); opt.zero_grad()
                    step += 1
                    if step % 50 == 0:
                        print(f"ep{ep+1} step{step}/{total_steps} loss={run_loss/(bi+1):.4f} lr={sched.get_last_lr()[0]:.2e}", flush=True)
            print(f"epoch {ep+1} done, avg loss {run_loss/len(loader):.4f}", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step, "epoch": ep}, last_path)
        torch.save({"model_state_dict": model.state_dict(), "config": {
            "lr": LR, "epochs": EPOCHS, "effective_batch": MICRO_BS*ACCUM, "fp16": False,
            "seed": SEED, "features": "concat(layer12,layer24)", "labels": "BMES41",
            "decode": "argmax", "selection": "final"}}, ck_path)
        print("saved:", ck_path, flush=True)
    else:
        ck = torch.load(ck_path, map_location="cpu")
        model.load_state_dict(ck["model_state_dict"])
        model.to(device)

    # dev 评估（final checkpoint，官方取法）
    preds = evaluate(model, dev_loader, device)
    res = three_metrics(preds, dev_gold, dev_texts)
    res["checkpoint"] = ck_path
    json.dump(res, open(os.path.join(OUT_DIR, "dev_three_metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("DEV:", json.dumps(res, ensure_ascii=False), flush=True)

    # test 预测 + 提交文件
    test_samples = json.load(open(os.path.join(BASE, "data/processed/test_for_pred.json"), encoding="utf-8"))
    test_ds = BMESDataset(os.path.join(BASE, "data/processed/test_for_pred.json"), tok)
    test_loader = DataLoader(test_ds, batch_size=16, collate_fn=collate)
    tpreds = evaluate(model, test_loader, device)
    sub_dir = os.path.join(BASE, "outputs/submission")
    os.makedirs(sub_dir, exist_ok=True)
    dst = os.path.join(sub_dir, "official_mirror_predict.json")
    n_ent = 0
    with open(dst, "w", encoding="utf-8") as f:
        for s, spans in zip(test_samples, tpreds):
            label = {}
            for a, b, t in spans:
                label.setdefault(t, {}).setdefault(s["text"][a:b+1], []).append([a, b])
            n_ent += len(spans)
            f.write(json.dumps({"id": s["id"], "label": label}, ensure_ascii=False) + "\n")
    folder = os.path.join(sub_dir, "cluener_mirror_submit")
    os.makedirs(folder, exist_ok=True)
    import shutil
    shutil.copy(dst, os.path.join(folder, "cluener_predict.json"))
    zp = os.path.join(sub_dir, "submit_mirror.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(folder, "cluener_predict.json"), "cluener_mirror_submit/cluener_predict.json")
    sha = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    json.dump({"file": dst, "zip": zp, "sha256": sha, "lines": len(test_samples), "entities": n_ent,
               "dev": res},
              open(os.path.join(sub_dir, "mirror_manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"SUBMISSION: {zp} | {len(test_samples)} lines | {n_ent} entities | sha256 {sha[:16]}", flush=True)


if __name__ == "__main__":
    main()