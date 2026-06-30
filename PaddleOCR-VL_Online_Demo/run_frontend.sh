#!/bin/bash

# Script to run the Gradio frontend app in its own virtual environment

cd "$(dirname "$0")"

# Check if virtual environment exists
if [ ! -d "gradio_env" ]; then
    echo "Creating virtual environment..."
    python3 -m venv gradio_env
fi

# Activate virtual environment
source gradio_env/bin/activate

export API_URL="${API_URL:-http://127.0.0.1:8000/ocr}"
export GRADIO_LOCAL_DEV_MODE="${GRADIO_LOCAL_DEV_MODE:-1}"

# Install requirements if not already installed
if ! pip list | grep -q gradio; then
    echo "Installing requirements..."
    pip install -r requirements.txt
fi

echo "Starting Gradio frontend app..."
python app.py
