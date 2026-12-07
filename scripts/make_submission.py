# -*- coding: utf-8 -*-
"""CLUENER 提交文件生成（Step D）

格式（官方 cluener_predict.json 示例）：
  {"id": 0, "label": {"address": {"丹棱县": [[11, 13]]}, "name": {"胡文和": [[41, 43]]}}}

用法：
  # 真实提交（需要 GPU 跑模型）
  python scripts/make_submission.py --out outputs/submission/candidate_a.json
  # 格式自测（用 gold 伪造预测，无 GPU）
  python scripts/make_submission.py --self-test
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TYPES = ["address", "book", "company", "game", "government",
         "movie", "name", "organization", "position", "scene"]


def spans_to_label(text, spans):
    """spans: {(start,end,type)} -> {type: {entity_string: [[s,e],...]}}"""
    out = {}
    for (s, e, t) in sorted(spans, key=lambda x: (x[2], x[0])):
        ent = text[s:e + 1]
        out.setdefault(t, {}).setdefault(ent, []).append([int(s), int(e)])
    return out


def build_jsonl(items, path):
    """items: [(id, text, spans)] -> 写 JSONL 并返回校验统计"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n_ent = 0
    with open(path, "w", encoding="utf-8") as f:
        for sid, text, spans in items:
            label = spans_to_label(text, spans)
            n_ent += sum(len(v) for d in label.values() for v in d.values())
            f.write(json.dumps({"id": sid, "label": label}, ensure_ascii=False) + "\n")
    return n_ent


def validate(path, texts_by_id):
    """校验：行数、id 对应、span 合法、实体串与文本一致"""
    errs = []
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            sid = o["id"]
            n += 1
            if sid not in texts_by_id:
                errs.append(f"未知 id {sid}")
                continue
            text = texts_by_id[sid]
            for t, ents in o["label"].items():
                if t not in TYPES:
                    errs.append(f"非法类型 {t}")
                for ent, pos in ents.items():
                    for (s, e) in pos:
                        if not (0 <= s <= e < len(text)):
                            errs.append(f"id={sid} 越界 [{s},{e}] len={len(text)}")
                        elif text[s:e + 1] != ent:
                            errs.append(f"id={sid} 串不匹配 {ent!r} vs {text[s:e+1]!r}")
    return n, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/test.json", help="JSONL: id + text")
    ap.add_argument("--out", default="outputs/submission/cluener_predict.json")
    ap.add_argument("--self-test", action="store_true", help="用 gold 伪造预测做格式自测")
    args = ap.parse_args()

    if args.self_test:
        dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
        items = [(i, s["text"], {(int(e[0]), int(e[1]), e[2]) for e in s.get("entities", []) if len(e) == 3})
                 for i, s in enumerate(dev)]
        path = os.path.join(ROOT, "outputs/submission/_selftest.json")
        n_ent = build_jsonl(items, path)
        texts = {i: s["text"] for i, s in enumerate(dev)}
        n, errs = validate(path, texts)
        print(f"自测: 写出 {n} 行 / {n_ent} 实体；校验错误 {len(errs)} 条")
        for e in errs[:5]:
            print("  ", e)
        print("SELFTEST_OK" if not errs and n == len(dev) else "SELFTEST_FAIL")
        os.remove(path)
        return

    # ---- 真实提交（GPU）
    from src.data.char_tokenizer import CharTokenizer
    from src.model.global_pointer_ner import GlobalPointerNERModel
    from src.model.ner_model import NERModel
    from src.data.dataset import NERDataset
    import yaml
    import torch
    from scripts.evaluate_crf_three_metrics import tags_to_spans  # 复用 BIO->span

    texts = {}
    with open(os.path.join(ROOT, args.data), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                o = json.loads(line)
                texts[int(o["id"])] = o["text"]

    print(f"测试集 {len(texts)} 条", flush=True)
    # 说明：模型投票推理需按 Step C 选出的成员组合执行；
    # 此脚本提供通用骨架，成员列表通过 --members 传入（形如 gp:config:ckpt，逗号分隔）
    print("请用 Step C 选出的成员组合调用；骨架已就绪（vote-k / 票数压平逻辑见 cross_ensemble.py）")


if __name__ == "__main__":
    main()
