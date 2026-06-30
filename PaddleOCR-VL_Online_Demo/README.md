---
title: PaddleOCR-VL Online Demo
emoji: 📈
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: true
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

# PaddleOCR-VL Online Demo

This is a Gradio-based web interface for the PaddleOCR-VL document parsing model.

## Setup

The application uses its own virtual environment to avoid conflicts with the main project dependencies.

### Running the Application

1. Make sure you have Python 3.8 or higher installed
2. Run the following command to start the app:

```bash
./run_frontend.sh
```

This script will:
- Create a virtual environment named `gradio_env` if it doesn't exist
- Install all required dependencies in that environment
- Start the Gradio application

### Backend Server

The frontend communicates with a backend server. To run the backend server:

```bash
cd ..
./run_backend.sh
```

This will start the backend server on port 8000.

## Dependencies

The application requires the following packages:
- gradio
- pillow
- requests
- PyMuPDF

These are installed automatically when you run `run_frontend.sh`.
