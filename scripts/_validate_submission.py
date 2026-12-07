# -*- coding: utf-8 -*-
"""校验提交文件：行数、id、越界、实体串一致性、类型分布"""
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    rel = sys.argv[1] if len(sys.argv) > 1 else "outputs/submission/candidate_a_clean4_electra.json"
    texts = {}
    for line in open(os.path.join(ROOT, "data/raw/test.json"), encoding="utf-8"):
        if line.strip():
            o = json.loads(line)
            texts[int(o["id"])] = o["text"]
    rows = [json.loads(l) for l in open(os.path.join(ROOT, rel), encoding="utf-8") if l.strip()]
    ids = [r["id"] for r in rows]
    print(f"行数 {len(rows)} | 测试集 {len(texts)} | id 覆盖 {len(set(ids))} | 范围 {min(ids)}-{max(ids)}")
    errs, n_ent = [], 0
    types = collections.Counter()
    for r in rows:
        t = texts.get(r["id"])
        if t is None:
            errs.append("未知 id %s" % r["id"])
            continue
        for typ, ents in r["label"].items():
            for ent, pos in ents.items():
                for se in pos:
                    s, e = int(se[0]), int(se[1])
                    n_ent += 1
                    types[typ] += 1
                    if not (0 <= s <= e < len(t)):
                        errs.append("越界 id=%s [%d,%d] len=%d" % (r["id"], s, e, len(t)))
                    elif t[s:e + 1] != ent:
                        errs.append("串不符 id=%s %r vs %r" % (r["id"], ent, t[s:e + 1]))
    print(f"实体总数 {n_ent} | 校验错误 {len(errs)}")
    print("类型分布:", dict(types))
    if errs:
        for e in errs[:5]:
            print("  ", e)
    print("VALID" if not errs and len(rows) == len(texts) else "INVALID")


if __name__ == "__main__":
    main()
