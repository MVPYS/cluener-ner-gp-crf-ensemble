"""下载 RoBERTa-wwm-ext 模型到本地

方法一（推荐）：ModelScope 国内源，速度快
    pip install modelscope
    python -c "from modelscope import snapshot_download; snapshot_download('iic/nlp_roberta_backbone_wwm_ext_std', cache_dir='data/models')"

方法二：HuggingFace CLI
    pip install -U huggingface_hub
    huggingface-cli download hfl/roberta-wwm-ext --local-dir data/models/roberta-wwm-ext

方法三：Python 直接下载（需先执行 huggingface-cli login 登录）
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained("hfl/roberta-wwm-ext")
    model.save_pretrained("data/models/roberta-wwm-ext")
    tokenizer = AutoTokenizer.from_pretrained("hfl/roberta-wwm-ext")
    tokenizer.save_pretrained("data/models/roberta-wwm-ext")

下载后将 config.yaml 中 encoder_name 改为 hfl/roberta-wwm-ext 即可。
"""
