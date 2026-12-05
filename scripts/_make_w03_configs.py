# -*- coding: utf-8 -*-
"""生成 word_vector_weight=0.3 的 full5 配置（GP 与 CRF）"""
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(BASE, "config")

WORD_LINE = 'word_embed_path: "data/models/cc.zh.300.vec"'
NEW_LINE = WORD_LINE + "\n  word_vector_weight: 0.3   # 词向量通道缩放（默认 1.0 时实测压过其他通道）"


def make(src_name, dst_name, out_old, out_new):
    t = open(os.path.join(CFG, src_name), encoding="utf-8").read()
    assert WORD_LINE in t, src_name
    t = t.replace(WORD_LINE, NEW_LINE)
    t = t.replace(out_old, out_new)
    open(os.path.join(CFG, dst_name), "w", encoding="utf-8").write(t)
    print("created", dst_name)


make("config_large_globalpointer_full5.yaml", "config_large_globalpointer_full5_w03.yaml",
     "outputs/gp_char/seed42_full5", "outputs/gp_char/seed42_full5_w03")
make("config_large_knowledge_crf_full5.yaml", "config_large_knowledge_crf_full5_w03.yaml",
     "outputs/crf_char/seed42_full5_v4", "outputs/crf_char/seed42_full5_v4_w03")
