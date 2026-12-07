# -*- coding: utf-8 -*-
"""生成候选提交清单（manifest）：文件哈希、成员、k、复现命令"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CANDS = {
    "candidate_a_clean4_electra.json": {
        "pool": ["clean_s42", "clean_s43", "clean_s44", "clean_s45", "electra_w03"],
        "gp_k": 2.25, "crf_w": 1.0,
        "dev_micro": 0.8249, "dev_macro": 0.8249, "dev_string_macro": 0.8274,
        "members_cli": [
            "config/config_large_globalpointer.yaml::outputs/gp_char/seed42/best_model.pt::0",
            "config/config_large_globalpointer.yaml::outputs/gp_char/seed43/best_model.pt::0",
            "config/config_large_globalpointer.yaml::outputs/gp_char/seed44/best_model.pt::0",
            "config/config_large_globalpointer.yaml::outputs/gp_char/seed45/best_model.pt::0",
            "config/config_large_globalpointer_electra_w03.yaml::outputs/gp_char/electra_w03/best_model.pt::1",
        ],
    },
    "candidate_b_clean4_macrecipe_electra.json": {
        "pool": ["clean_s42", "clean_s43", "clean_s44", "clean_s45",
                 "macbert_recipe", "electra_w03"],
        "gp_k": 3.25, "crf_w": 1.0,
        "dev_micro": 0.8266, "dev_macro": 0.8258, "dev_string_macro": 0.8285,
        "members_cli": [
            "config/config_large_globalpointer.yaml::outputs/gp_char/seed42/best_model.pt::0",
            "config/config_large_globalpointer.yaml::outputs/gp_char/seed43/best_model.pt::0",
            "config/config_large_globalpointer.yaml::outputs/gp_char/seed44/best_model.pt::0",
            "config/config_large_globalpointer.yaml::outputs/gp_char/seed45/best_model.pt::0",
            "config/config_large_globalpointer_macbert_recipe.yaml::outputs/gp_char/macbert_recipe/best_model.pt::1",
            "config/config_large_globalpointer_electra_w03.yaml::outputs/gp_char/electra_w03/best_model.pt::1",
        ],
    },
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    out = {}
    for name, meta in CANDS.items():
        path = os.path.join(ROOT, "outputs/submission", name)
        if not os.path.exists(path):
            print("缺文件:", name)
            continue
        rows = sum(1 for _ in open(path, encoding="utf-8"))
        n_ent = 0
        for line in open(path, encoding="utf-8"):
            o = json.loads(line)
            for ents in o["label"].values():
                n_ent += sum(len(v) for v in ents.values())
        meta = dict(meta)
        meta.update({
            "file": "outputs/submission/" + name,
            "sha256": sha256(path),
            "bytes": os.path.getsize(path),
            "lines": rows,
            "entities": n_ent,
            "reproduce_cmd": (
                "python scripts/make_submission_ensemble.py --gp-k %s --crf-w 1 "
                "--out outputs/submission/%s --members %s"
                % (meta["gp_k"], name, " ".join('"%s"' % m for m in meta["members_cli"]))
            ),
            "expected_online": round(meta["dev_string_macro"] * 100 - 1.63, 2),
        })
        out[name] = meta
        print(f"{name}: {rows} 行 / {n_ent} 实体 / {meta['bytes']} B")
        print("  sha256:", meta["sha256"])
        print("  预期线上:", meta["expected_online"])

    dst = os.path.join(ROOT, "outputs/submission/manifest.json")
    json.dump(out, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("manifest ->", dst)


if __name__ == "__main__":
    main()
