# -*- coding: utf-8 -*-
"""以最优 6 成员池为底，穷举"再加 1 个成员"（权重 1.0 / 0.5），OOF 选 k"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
BEST = ["outputs/gp_char/gp_char_pred_cache.json",
        "outputs/gp_char/macbert_recipe_pred_cache.json",
        "outputs/gp_char/electra_pred_cache.json"]
EXTRAS = {
    "recipe4": "outputs/gp_char/recipe4_pred_cache.json",
    "recipe3": "outputs/gp_char/recipe3_pred_cache.json",
    "macbert_clean": "outputs/gp_char/macbert_pred_cache.json",
    "electra_recipe": "outputs/gp_char/electra_recipe_pred_cache.json",
    "w03_4": "outputs/gp_char/w03_pred_cache.json",
}
BASE_N = 6  # 4 clean + 1 macbert_recipe + 1 electra


def run(cmd):
    subprocess.call(cmd, cwd=ROOT)


def main():
    rows = []
    for name, path in EXTRAS.items():
        d = json.load(open(os.path.join(ROOT, path), encoding="utf-8"))
        n_extra = d["n_models"]
        merged = f"outputs/gp_char/_tmp_best6_plus_{name}.json"
        run([PY, "-X", "utf8", "scripts/merge_pred_caches.py", "--caches", *BEST, path,
             "--output", merged])
        for w in (1.0, 0.5):
            out = f"outputs/ensemble/wv_best6_plus_{name}_w{w:g}.json"
            weights = ",".join(["1"] * BASE_N + [str(w)] * n_extra)
            r = subprocess.run([PY, "-X", "utf8", "scripts/weighted_vote_oof.py",
                                "--cache", merged, "--weights", weights,
                                "--output", out], cwd=ROOT, capture_output=True, text=True)
            line = [l for l in r.stdout.splitlines() if "w=" in l]
            print(f"+{name} (w={w:g}):", line[-1] if line else r.stderr[-200:], flush=True)
            if os.path.exists(os.path.join(ROOT, out)):
                d2 = json.load(open(os.path.join(ROOT, out), encoding="utf-8"))
                rows.append({"extra": name, "w": w, "micro": d2["micro"],
                             "macro": d2["macro"], "string_macro": d2["string_macro"]})

    rows.sort(key=lambda r: -r["string_macro"])
    print("\n===== Top 5 =====")
    for r in rows[:5]:
        print(f"+{r['extra']:<14} w={r['w']:<4g} micro={r['micro']:.4f} macro={r['macro']:.4f} s-macro={r['string_macro']:.4f}")
    json.dump(rows, open(os.path.join(ROOT, "outputs/ensemble/best6_plus_search.json"), "w",
                         encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
