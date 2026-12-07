# -*- coding: utf-8 -*-
"""下载异构编码器权重到 data/models/（Step B 前置）

- hfl/chinese-macbert-large
- hfl/chinese-electra-180g-large-discriminator（序列标注必须用 discriminator）
只下 PyTorch 权重与分词文件，跳过 TF/Flax/ONNX。
"""
import os
import time

from huggingface_hub import snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = [
    ("hfl/chinese-macbert-large", "data/models/chinese-macbert-large"),
    ("hfl/chinese-electra-180g-large-discriminator", "data/models/chinese-electra-large-discriminator"),
]
ALLOW = ["config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json",
         "pytorch_model.bin", "model.safetensors"]
IGNORE = ["*.h5", "*.msgpack", "*.onnx", "tf_model*", "flax_model*", "*.ot", "*.ckpt"]


def main():
    for repo, rel in TARGETS:
        dst = os.path.join(ROOT, rel)
        if os.path.exists(os.path.join(dst, "config.json")) and (
                os.path.exists(os.path.join(dst, "pytorch_model.bin"))
                or os.path.exists(os.path.join(dst, "model.safetensors"))):
            print(f"[skip] {repo} 已存在", flush=True)
            continue
        t0 = time.time()
        print(f"[download] {repo} -> {rel}", flush=True)
        snapshot_download(repo_id=repo, local_dir=dst, allow_patterns=ALLOW,
                          ignore_patterns=IGNORE, resume_download=True)
        size = sum(os.path.getsize(os.path.join(dst, f)) for f in os.listdir(dst)
                   if os.path.isfile(os.path.join(dst, f)))
        print(f"[done] {repo} {size/1024**3:.2f} GB, {time.time()-t0:.0f}s", flush=True)
    print("DOWNLOAD_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
