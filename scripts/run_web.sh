#!/bin/bash
# 启动 Web 界面
# 用法: ./scripts/run_web.sh [--checkpoint outputs/best_model.pt]

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$SCRIPT_DIR"

CHECKPOINT=""
if [ -n "$1" ]; then
    CHECKPOINT="--checkpoint $1"
fi

echo "启动 Web 界面..."
echo "访问地址: http://localhost:7860"

python -m web.app --host 0.0.0.0 --port 7860 $CHECKPOINT
