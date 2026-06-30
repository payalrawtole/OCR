#!/bin/bash

# Script to run the backend server in its own virtual environment

cd "$(dirname "$0")"

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

export PADDLEOCR_VL_MODEL_ID="${PADDLEOCR_VL_MODEL_ID:-AuditAid/PaddleOCR-VL-1.6-0.9B:latest}"
export PADDLEOCR_VL_BACKEND="${PADDLEOCR_VL_BACKEND:-ollama}"
export PADDLEOCR_VL_SERVER_URL="${PADDLEOCR_VL_SERVER_URL:-http://192.168.1.82:11434/v1}"
export OLLAMA_CHAT_URL="${OLLAMA_CHAT_URL:-http://192.168.1.82:11434/api/chat}"
export PADDLEOCR_FAST_PREPROCESS="${PADDLEOCR_FAST_PREPROCESS:-1}"
export PADDLEOCR_MAX_IMAGE_SIDE="${PADDLEOCR_MAX_IMAGE_SIDE:-2200}"

# Install requirements if not already installed
if ! python -c "import fastapi, uvicorn, multipart, aiohttp" >/dev/null 2>&1; then
    echo "Installing requirements..."
    pip install -r requirements.txt
fi

echo "Starting backend server on port 8000..."
uvicorn backend:app --host 127.0.0.1 --port 8000
