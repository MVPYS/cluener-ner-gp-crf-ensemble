import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys, argparse, logging, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logger = logging.getLogger(__name__)

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import uvicorn, yaml, torch

app = FastAPI(title="知识增强中文命名实体识别 (CLUENER2020)")
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

model, baseline_model, config, gp_mode = None, None, None, False

ENTITY_COLORS = {
    "address": "#FF6B6B", "book": "#4ECDC4", "company": "#45B7D1",
    "game": "#96CEB4", "government": "#FFEAA7", "movie": "#DDA0DD",
    "name": "#98D8C8", "organization": "#F7DC6F", "position": "#BB8FCE", "scene": "#82E0AA",
}


def load_baseline_model(config, checkpoint_path):
    global baseline_model
    from src.model.ner_model import NERModel
    baseline_model = NERModel(config, knowledge=None)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    baseline_model.load_state_dict(ckpt["model_state_dict"])
    baseline_model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline_model.to(device)
    logger.info("Baseline model loaded: %s", checkpoint_path)


def load_model(config_path, checkpoint_path, ensemble_path=None, baseline_checkpoint_path=None, gp_ensemble_path=None):
    global model, baseline_model, config, gp_mode
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

        if gp_ensemble_path:
            from src.gp_ensemble_model import GPEnsembleModel
            model = GPEnsembleModel.load(gp_ensemble_path)
            gp_mode = True
            logger.info("GlobalPointer ensemble model loaded: %s", gp_ensemble_path)
            if baseline_checkpoint_path and os.path.exists(baseline_checkpoint_path):
                load_baseline_model(config, baseline_checkpoint_path)
            return

        if ensemble_path:
            from src.multi_ensemble_model import MultiEnsembleModel
            model = MultiEnsembleModel.load(ensemble_path)
            logger.info("Multi-ensemble model loaded: %s", ensemble_path)
            if baseline_checkpoint_path and os.path.exists(baseline_checkpoint_path):
                load_baseline_model(config, baseline_checkpoint_path)
            return

        from src.model.ner_model import NERModel

    # 构建知识词表
    from src.knowledge import WordVectorKnowledge, GeoNamesKnowledge, OpenConceptsKnowledge
    knowledge_sources = {}
    knowledge_sources["word_vector"] = WordVectorKnowledge.build_from_train_file(
        config["data"]["processed_dir"],
        embedding_path=config["model"].get("word_embed_path", "data/models/cc.zh.300.vec"),
        embedding_dim=config["model"].get("word_embed_dim", 200),
    )
    # 加载 GeoNames 缓存 (由训练脚本首次构建)
    geo = GeoNamesKnowledge(knowledge_dim=config["model"].get("geonames_dim", 128))
    cache_path = config["model"].get("geonames_cache", "data/processed/geonames_cache.json")
    if os.path.exists(cache_path):
        geo.load_cache(cache_path)
        knowledge_sources["geonames"] = geo
        logger.info("GeoNames 缓存已加载: %d 实体", len(geo.entity_attrs))
    else:
        logger.warning("GeoNames 缓存不存在，跳过地理知识增强")
    # 加载 OpenConcepts 缓存 (由训练脚本首次构建)
    if config["model"].get("openconcepts_enabled", True):
        oc = OpenConceptsKnowledge(knowledge_dim=config["model"].get("openconcepts_dim", 128))
        oc_cache = config["model"].get("openconcepts_cache", "data/processed/openconcepts_cache.json")
        if oc.load_cache(oc_cache):
            knowledge_sources["openconcepts"] = oc
            logger.info("OpenConcepts 缓存已加载: %d 实体", len(oc.entity_concepts))
        else:
            logger.warning("OpenConcepts 缓存不存在，跳过概念知识增强")
    knowledge = knowledge_sources["word_vector"]
    logger.info("知识词表加载完成")

    model = NERModel(config, knowledge=knowledge)
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info("Model loaded: %s", checkpoint_path)
    else:
        logger.warning("No checkpoint, using random weights")


def build_html_entities(text, entities, colors):
    if not entities:
        return f"<span>{text}</span>"
    sorted_entities = sorted(entities, key=lambda e: (e["start"], -e["end"]))
    html_parts, pos = [], 0
    for ent in sorted_entities:
        s, e_idx = ent["start"], ent["end"]
        if s > pos:
            html_parts.append(text[pos:s])
        color = colors.get(ent["type"], "#999")
        html_parts.append(
            f'<span class="entity" style="background:{color}40;border:2px solid {color};'
            f'border-radius:4px;padding:1px 3px;" title="{ent["type"]} (score:{ent.get("score",0):.3f})">'
            f'{text[s:e_idx+1]}<sub style="font-size:10px;color:{color};font-weight:bold;">{ent["type"]}</sub></span>'
        )
        pos = e_idx + 1
    if pos < len(text):
        html_parts.append(text[pos:])
    return "".join(html_parts)


def get_index_html():
    legend_items = "".join(
        f'<span class="legend-item" style="--color: {c};">{t}</span>\n                    '
        for t, c in ENTITY_COLORS.items()
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>知识增强中文命名实体识别</title>
<link rel="stylesheet" href="/static/style.css"></head>
<body><div class="container">
<header><h1>🔬 知识增强命名实体识别</h1>
<p class="subtitle">Knowledge-Enhanced Chinese NER</p>
<p class="tagline">BERT + 词向量知识增强 | CLUENER2020</p></header>
<main>
<section class="input-section">
<form id="predict-form" onsubmit="return handleSubmit(event)">
<div class="form-group"><label for="text">输入文本：</label>
<textarea id="text" name="text" rows="4" placeholder="例如：阿里巴巴集团董事局主席马云出席世界互联网大会" required></textarea></div>
<button type="submit" class="btn-predict">🔍 识别实体</button></form></section>
<section class="legend-section"><h3>CLUENER2020 实体类型 (10种)</h3>
<div class="legend">{legend_items}</div></section>
<section id="result-section" class="result-section" style="display:none;">
<h2>📊 识别结果</h2><div id="result-content"></div></section>
</main><footer><p>毕业设计 · 知识增强中文命名实体识别 · CLUENER2020</p></footer></div>
<script>
async function handleSubmit(e) {{
    e.preventDefault();
    const btn = e.target.querySelector(".btn-predict");
    btn.disabled = true; btn.textContent = "⏳ 识别中...";
    const r = document.getElementById("result-section");
    const c = document.getElementById("result-content");
    r.style.display = "none";
    try {{
        const f = new FormData(e.target);
        f.append("text", document.getElementById("text").value);
        const resp = await fetch("/predict", {{ method: "POST", body: f }});
        c.innerHTML = await resp.text(); r.style.display = "block";
    }} catch(err) {{
        c.innerHTML = '<div class="result-error">请求失败: ' + err.message + '</div>';
        r.style.display = "block";
    }}
    btn.disabled = false; btn.textContent = "🔍 识别实体";
    return false;
}}
</script></body></html>"""


def get_result_html(text, entities_k, entities_nk, left_title, right_title):
    def build_card(title, entities):
        html_ent = build_html_entities(text, entities, ENTITY_COLORS)
        items = ""
        for ent in entities:
            c = ENTITY_COLORS.get(ent["type"], "#999")
            items += f'<li>{ent["text"]} - <span class="tag" style="background:{c}">{ent["type"]}</span></li>\n'
        return f"""<div class="result-card">
<h3>{title}</h3>
<div class="entity-text">{html_ent}</div>
<div class="entity-detail"><p>共识别 <strong>{len(entities)}</strong> 个实体</p><ul>{items}</ul></div></div>"""

    return f"""<div class="result-panel">
<div class="result-comparison">
{build_card(left_title, entities_k)}
{build_card(right_title, entities_nk)}
</div></div>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return get_index_html()


@app.post("/predict", response_class=HTMLResponse)
async def predict(text: str = Form(...)):
    if not text.strip() or model is None:
        return '<div class="result-error">请输入文本或模型未加载</div>'
    try:
        if gp_mode:
            entities_k = model.predict(text)
            if baseline_model is not None:
                entities_nk = baseline_model.predict(text, use_knowledge=False)
                left_title = f"✅ GlobalPointer ({model.n_models} 模型投票集成)"
                right_title = "❌ Baseline (CRF 单模型)"
            else:
                entities_nk = model.predict_single(text)
                left_title = f"✅ GlobalPointer ({model.n_models} 模型投票集成)"
                right_title = "❌ Baseline (单模型)"
        else:
            entities_k = model.predict(text, use_knowledge=True)
            if baseline_model is not None:
                entities_nk = baseline_model.predict(text, use_knowledge=False)
                left_title = "✅ 有知识增强 (4 模型 Ensemble)"
                right_title = "❌ 无知识增强 Baseline"
            elif hasattr(model, "predict_baseline"):
                entities_nk = model.predict_baseline(text)
                left_title = "✅ 有知识增强 (4 模型 Ensemble)"
                right_title = "❌ Baseline (单模型)"
            else:
                entities_nk = model.predict(text, use_knowledge=False)
                left_title = "✅ 有知识增强 (词向量)"
                right_title = "❌ 无知识增强 (Baseline)"
        return get_result_html(text, entities_k, entities_nk, left_title, right_title)
    except Exception as e:
        logger.exception("Prediction failed")
        return f'<div class="result-error">预测失败: {str(e)}</div>'


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}


def main():
    parser = argparse.ArgumentParser(description="Web UI (CLUENER2020)")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--ensemble", type=str, default=None, help="多模型集成 checkpoint (.pt)")
    parser.add_argument("--gp-ensemble", type=str, default=None, help="GlobalPointer 多 seed 集成 artifact (.pt)")
    parser.add_argument("--baseline-checkpoint", type=str, default=None, help="无知识增强 Baseline checkpoint")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    load_model(args.config, args.checkpoint, args.ensemble, args.baseline_checkpoint, args.gp_ensemble)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
