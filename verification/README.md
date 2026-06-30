Evaluation Pipeline Verification

This folder contains a backend-level verification harness for the new AI Answer Evaluation Pipeline. It keeps existing modules intact and appends a runnable test flow.

Files
- `samples.py`: sample assignment JSON and student OCR payloads.
- `test_evaluation_pipeline.py`: FastAPI `TestClient` script that uploads the assignment, runs evaluation, checks the returned structure, and verifies stored evaluation result retrieval.
- `setup.py`: optional helper to assert PyMongo availability against `mongodb://localhost:27017`.

Usage
Install evaluation requirements:
pip install -r requirements_evaluation.txt

Then run:
python verification/test_evaluation_pipeline.py

Notes
- The backend now exposes `/assignment/upload` and `/evaluation/run` endpoints.
- Semantic and LLM calls depend on the Ollama/Ollama-compatible embedding and chat endpoints configured in `backend.py`.
- If those services are unavailable, the verification will surface transport or connection errors from the evaluation pipeline rather than silently succeed.