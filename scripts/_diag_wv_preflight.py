# -*- coding: utf-8 -*-
"""词向量知识预检：构建耗时、词覆盖、单样本向量正确性"""
import json
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.knowledge import WordVectorKnowledge

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t0 = time.time()
wv = WordVectorKnowledge.build_from_train_file(
    os.path.join(BASE, "data/processed"),
    embedding_path=os.path.join(BASE, "data/models/cc.zh.300.vec"),
    embedding_dim=300,
)
print("构建耗时: %.1f 秒" % (time.time() - t0))
print("已映射词数: %d, 维度: %d" % (len(wv.word_vectors), wv.embedding_dim))

text = "腾讯公司推出了新款手机游戏原神"
t1 = time.time()
vecs = wv.get_knowledge_vectors(text, 128)
dt = (time.time() - t1) * 1000
v = vecs[1]
nz = sum(1 for i, row in enumerate(vecs) if any(abs(x) > 0 for x in row))
print("单样本提取: %.1f ms, 形状 (%d, %d), 非零位置数 %d" % (dt, len(vecs), len(vecs[0]), nz))
print("首个字符向量范数: %.4f" % (sum(x * x for x in v) ** 0.5))
