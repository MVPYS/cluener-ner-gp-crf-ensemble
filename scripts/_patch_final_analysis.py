# -*- coding: utf-8 -*-
"""修正 _final_analysis.py：异构单模改读 ensemble/single_*.json（含三口径）"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "_final_analysis.py")
t = open(P, encoding="utf-8").read()

pairs = [
    ('("MacBERT clean", "gp_char/macbert_w03_result.json")',
     '("MacBERT clean", "ensemble/single_macbert.json")'),
    ('("MacBERT recipe", "gp_char/macbert_recipe_result.json")',
     '("MacBERT recipe", "ensemble/single_macbert_recipe.json")'),
    ('("ELECTRA clean", "gp_char/electra_w03_result.json")',
     '("ELECTRA clean", "ensemble/single_electra.json")'),
    ('("ELECTRA recipe", "gp_char/electra_recipe_result.json")',
     '("ELECTRA recipe", "ensemble/single_electra_recipe.json")'),
]
for old, new in pairs:
    assert old in t, f"未找到: {old}"
    t = t.replace(old, new)

old2 = '            if "dev_strict_micro" in d:'
new2 = ('            if "dev_micro" in d:\n'
        '                out_rows.append({"system": name, "micro": d["dev_micro"],\n'
        '                                 "macro": d["dev_macro"], '
        '"string_macro": d["dev_string_macro"]})\n'
        '            elif "dev_strict_micro" in d:')
assert old2 in t
t = t.replace(old2, new2)
open(P, "w", encoding="utf-8").write(t)
print("patched")
