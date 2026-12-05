# -*- coding: utf-8 -*-
"""修正 export_candidates.py：topk 前掩掉 i>j 的无效对（否则名额被占用）"""
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "scripts", "export_candidates.py")
t = open(P, encoding="utf-8").read()

old = '''            for c in range(sc.size(1)):
                m = sc[b, c][1:L, 1:L]
                if m.numel() == 0:
                    continue
                flat = m.flatten()
                k = min(topk, flat.numel())
                vals, pos = torch.topk(flat, k)
                width = L - 1
                for v, p in zip(vals.tolist(), pos.tolist()):
                    i, j = 1 + p // width, 1 + p % width
                    if j < i:
                        continue
                    out[idx][(i - 1, j - 1, c)] = float(v)'''

new = '''            sub = sc[b, :, 1:L, 1:L]                    # [C, L-1, L-1]
            if sub.numel() == 0:
                continue
            n = L - 1
            rows = torch.arange(n).view(n, 1)
            cols = torch.arange(n).view(1, n)
            valid = cols >= rows                        # i<=j（token 坐标）
            for c in range(sub.size(0)):
                m = sub[c].masked_fill(~valid, -1e9)
                flat = m.flatten()
                k = min(topk, flat.numel())
                vals, pos = torch.topk(flat, k)
                for v, p in zip(vals.tolist(), pos.tolist()):
                    if v <= -1e8:
                        continue
                    i, j = 1 + p // n, 1 + p % n
                    out[idx][(i - 1, j - 1, c)] = float(v)'''

assert old in t, "pattern missing"
t = t.replace(old, new)
open(P, "w", encoding="utf-8").write(t)
print("patched")
