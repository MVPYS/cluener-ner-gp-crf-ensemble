# -*- coding: utf-8 -*-
"""配方栈冒烟：8 条样本、无评估，验证 FGM / R-Drop / EMA / LLRD 路径可跑"""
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
from src.model.global_pointer_ner import GlobalPointerNERModel
from src.training.gp_trainer import GPTrainer


def build_knowledge_sources(config):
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
        os.path.join(ROOT, "data/processed"),
        max_sememe_vocab=mc.get("max_sememe_vocab", 5000), sememe_dim=mc.get("sememe_dim", 64))
    s["gazetteer"] = GazetteerKnowledge.build_from_train_file(os.path.join(ROOT, "data/processed"))
    s["geonames"] = GeoNamesKnowledge.build_from_geonames(
        data_dir=os.path.join(ROOT, mc.get("geonames_data_dir", "data/geonames")),
        knowledge_dim=mc.get("geonames_dim", 128),
        cache_path=os.path.join(ROOT, mc.get("geonames_cache", "data/processed/geonames_cache.json")))
    if mc.get("openconcepts_enabled", True):
        s["openconcepts"] = OpenConceptsKnowledge.build_from_config(config)
    return s


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "config/config_large_globalpointer_w03_recipe.yaml"),
                              encoding="utf-8"))
    cfg["training"].update({
        "num_epochs": 1, "gradient_accumulation_steps": 2, "eval_steps": 10 ** 6,
        "fgm_start_epoch": 0, "output_dir": "outputs/_smoke_recipe", "log_dir": "outputs/_smoke_recipe",
        "train_batch_size": 2,
    })
    dev = json.load(open(os.path.join(ROOT, "data/processed/dev.json"), encoding="utf-8"))
    sub = dev[:8]
    tmp = os.path.join(ROOT, "data/processed/_smoke_recipe.json")
    json.dump(sub, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)

    tok = CharTokenizer.from_model_path(os.path.join(ROOT, cfg["model"]["local_model_path"]))
    ks = build_knowledge_sources(cfg)
    ds = NERDataset(tmp, tok, max_seq_length=128, knowledge_sources=ks)
    model = GlobalPointerNERModel(cfg).cuda()
    tr = GPTrainer(model, cfg)
    tr.train(ds, eval_dataset=None)
    os.remove(tmp)
    print("RECIPE_SMOKE_OK")


if __name__ == "__main__":
    main()
