# CLUENER2020 细粒度命名实体识别：GlobalPointer × CRF 跨架构集成

基于 `RoBERTa-wwm-ext-large` 的中文细粒度 NER 系统（CLUENER2020，10 类实体）。
最终系统为 **4 个 GlobalPointer（多 seed）+ 1 个 CRF 的多数投票集成**，配合票数优先的非重叠压平解码。

## 主要结果（CLUENER2020 dev，1343 条）

| 系统 | 严格 micro F1 | 官方宏平均 F1 | 官方提交口径 F1* |
|---|---|---|---|
| CRF 干净基线（单模型） | 0.8026 | 0.7972 | 0.8000 |
| GlobalPointer 干净（单模型 seed42） | 0.8025 | 0.8045 | 0.8045 |
| GP recipe（最强单模型） | 0.8117 | 0.8114 | 0.8139 |
| **GP×4 + CRF 投票集成（k≥3，票数优先压平）** | **0.8218** | **0.8219** | **0.8248** |

\* 官方提交口径 = CLUE `score.py` 风格：句内"实体字符串+类型"匹配、10 类宏平均。
CLUENER 的 test 标注不公开，上表均为 **dev 集**结果；官方报告的 RoBERTa-wwm-large-ext
基线 0.8042 为 **test 线上分**（见 [CLUENER2020](https://github.com/CLUEbenchmark/CLUENER2020)），
划分与口径不同，不与本表直接相减。

收益拆解（dev 严格 micro）：方法层（CRF → 最强单模型）+0.91，集成层 +1.01。

### 关于"嵌套实体"的诚实说明

CLUENER2020 在标注层面是**平坦数据集**（dev gold 3072 个实体中嵌套数为 0）。
GlobalPointer 天然支持嵌套解码，但本数据上模型产生的嵌套/重叠预测均为假阳性；
因此最终系统采用**非重叠压平解码**（票数优先贪心），并验证了压平前后 F1 中性。
支持嵌套的解码框架 + 平坦数据实测 + 预测嵌套全为 FP 的机制分析，见 `交接文档.md` 29.10 节。

### 关于知识增强

仓库包含完整的知识增强模块（HowNet 义原、地名词典、GeoNames、OpenConcepts、词向量，
`src/knowledge/`）及逐通道消融配置。消融结论：在 4-seed 协议下知识通道对最终集成
无显著增益，故最终系统使用干净模型。消融记录见 `交接文档.md` 第 28–29 章。

## 仓库结构

```
src/                 模型（GlobalPointer / CRF）、知识通道、数据与训练器
scripts/             训练、评估、集成、口径核对、提交导出脚本
config/              全部实验配置（含官方配方镜像与 fp32 对照）
web/                 FastAPI 演示前端
data/raw/            CLUENER2020 官方原始数据（train/dev/test，test 无标注）
data/processed/      预处理后的 train/dev（字符坐标 span 格式）
data/dictionaries/   地名词典（行政区划）
results/             关键评估结果 JSON（可离线复核）
交接文档.md           完整实验日志（含全部消融与口径审计）
```

## 复现步骤

### 1. 环境

```bash
pip install -r requirements.txt
# Windows 下 torch+numpy 需设 KMP_DUPLICATE_LIB_OK=TRUE
```

### 2. 下载预训练模型（不随仓库分发）

从 HuggingFace（或 hf-mirror.com）下载到 `data/models/`：
- [hfl/chinese-roberta-wwm-ext-large](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) → `data/models/chinese-roberta-wwm-ext-large`

### 3. 训练

```bash
# GlobalPointer 干净基线，4 个 seed
python scripts/train_gp_multi_seed.py --config config/config_large_globalpointer.yaml \
    --seeds 42 43 44 45 --epochs 20 --no-knowledge --evaluate

# CRF 干净基线
python scripts/train.py --config config/config_large_clean_crf.yaml --no-knowledge --no-weak-oversample
```

### 4. 导出预测与集成评估

```bash
# GP 4-seed 预测缓存（dev）
python scripts/gp_ensemble.py --config config/config_large_globalpointer.yaml \
    --checkpoints outputs/gp_char/seed42/best_model.pt outputs/gp_char/seed43/best_model.pt \
                  outputs/gp_char/seed44/best_model.pt outputs/gp_char/seed45/best_model.pt \
    --min-vote 2 --pred-cache outputs/gp_char/gp_char_pred_cache.json

# CRF 预测
python scripts/crf_predict_spans.py --config config/config_large_clean_crf.yaml \
    --checkpoint outputs/crf_char/seed42/best_model.pt --output outputs/crf_char/crf_char_pred_spans.json

# 三级消融 + 官方口径（micro / 宏平均 / 提交口径）
python scripts/evaluate_official_ablation.py

# 生成官方线上提交文件（test 预测，含 dev 协议自检 0.8218）
python scripts/export_test_submission.py
```

评估口径与官方 `SeqEntityScore` 的等价性验证：`scripts/_diag_metric_equiv.py`、
`scripts/official_metric_ref/`（非重叠预测下逐位一致）。

## 许可

- 代码：MIT（见 LICENSE）
- CLUENER2020 数据：遵循 [CLUEbenchmark](https://github.com/CLUEbenchmark/CLUENER2020) 官方条款，仅供研究使用
- 预训练模型：遵循 HFL 官方条款

## 致谢

[CLUEbenchmark/CLUENER2020](https://github.com/CLUEbenchmark/CLUENER2020)、
[HFL Chinese-BERT-wwm](https://github.com/ymcui/Chinese-BERT-wwm)、
[GlobalPointer（苏剑林）](https://kexue.fm/archives/8373)。