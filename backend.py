import base64
import json
import os
import re
import requests
import time
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import Field
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageDraw, ImageFont

if TYPE_CHECKING:
    import fitz as _fitz  # type: ignore[import-untyped] noqa: F401

try:
    from paddleocr import PaddleOCRVL
except ImportError:
    PaddleOCRVL = None

from assignment_mapping import (
    create_assignment,
    get_evaluation_mapping,
    map_evaluation,
    upload_answer_key,
)
from assignment_mapping.models import AssignmentCreate, AnswerKeyUpload, EvaluationMapRequest
from evaluation.models import AssignmentUpload, EvaluationRequest, EvaluationResult
from evaluation.service import evaluate_assignment

# Configure cache directories to avoid permission issues
os.environ.setdefault(
    "PADDLE_PDX_CACHE_HOME",
    str(Path(__file__).resolve().parent / ".paddlex_cache"),
)
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / ".matplotlib_cache"),
)
os.environ.setdefault(
    "XDG_CACHE_HOME",
    str(Path(__file__).resolve().parent / ".cache"),
)

MODEL_ID = os.environ.get("PADDLEOCR_VL_MODEL_ID", "PaddleOCR-VL-1.6-0.9B")
VL_BACKEND_RAW = os.environ.get("PADDLEOCR_VL_BACKEND", "ollama").strip().lower()
VL_BACKEND = (
    "ollama"
    if VL_BACKEND_RAW == "ollama"
    else "native"
    if VL_BACKEND_RAW in {"local", "native"}
    else VL_BACKEND_RAW
)
# Default Ollama server URL. Ollama typically runs on port 11434.
VL_SERVER_URL = os.environ.get(
    "PADDLEOCR_VL_SERVER_URL",
    "http://103.204.53.106:11434/v1",
)
OLLAMA_CHAT_URL = os.environ.get("OLLAMA_CHAT_URL", "http://103.204.53.106:11434/api/chat")

app = FastAPI(title="PaddleOCR-VL Backend")

cors_origins = [
    origin.strip()
    for origin in os.environ.get("PADDLEOCR_CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Loading PaddleOCR-VL pipeline...")

device = "cpu"

def _check_ollama_model_available() -> None:
    """
    Verify the configured Ollama model exists on the server.
    Prints a warning if the model is not found or if we cannot verify.
    Does NOT raise an exception (non-fatal; the error will surface at request time).
    """
    if VL_BACKEND != "ollama":
        return
    try:
        parsed = urlparse(OLLAMA_CHAT_URL)
        base_url = f"{parsed.scheme}://{parsed.netloc}"
        print(f"Checking Ollama model '{MODEL_ID}' at {base_url} ...", flush=True)
        resp = requests.get(f"{base_url}/api/tags", timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            models = data.get("models", [])
            available = []
            for m in models:
                name = m.get("name", "")
                model_name = name
                # On newer Ollama versions the name may include a digest-like suffix
                if ":" in name:
                    model_name = name
                available.append(name)
            if MODEL_ID not in available and not any(MODEL_ID.split(":")[0] in m for m in available):
                print(
                    f"WARNING: Model '{MODEL_ID}' was NOT found in Ollama's list of installed models.\n"
                    f"  Available models on this server: {available}\n"
                    f"  To install it, run:  ollama pull {MODEL_ID}\n"
                    f"  Then restart this backend.",
                    flush=True,
                )
            else:
                print(f"Ollama model '{MODEL_ID}' found on server.", flush=True)
        else:
            print(
                f"WARNING: Could not verify Ollama model list (HTTP {resp.status_code}). "
                f"Proceeding anyway; the error will surface at request time.",
                flush=True,
            )
    except requests.exceptions.ConnectionError as exc:
        print(
            f"WARNING: Cannot connect to Ollama server at {base_url} ({exc}).\n"
            f"  Ensure Ollama is running and accessible at that address.\n"
            f"  Proceeding anyway; the error will surface at request time.",
            flush=True,
        )
    except Exception as exc:
        print(f"WARNING: Ollama model check failed: {exc}", flush=True)


ocr_progress: dict[str, dict[str, Any]] = defaultdict(dict)

ocr_engine = None
if VL_BACKEND != "ollama":
    if PaddleOCRVL is None:
        raise RuntimeError(
            "PaddleOCR-VL backend is configured, but paddleocr/PaddleOCRVL is not installed. "
            "Install the required dependency or set PADDLEOCR_VL_BACKEND=ollama."
        )
    try:
        ocr_engine = PaddleOCRVL(
            pipeline_version="v1.5",
            vl_rec_model_name=MODEL_ID,
            vl_rec_backend=VL_BACKEND,
            vl_rec_server_url=VL_SERVER_URL,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_ocr_for_image_block=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to start OCR pipeline: {exc}") from exc
else:
    _check_ollama_model_available()

print("MODEL READY")


@app.get("/ocr/status/{request_id}")
async def ocr_status(request_id: str):
    status = ocr_progress.get(request_id, {})
    return {
        "request_id": request_id,
        "status": status.get("status", "unknown"),
        "pages_done": status.get("pages_done", 0),
        "pages_total": status.get("pages_total", 0),
        "text": status.get("text", ""),
        "structured_answers": status.get("structured_answers", []),
        "error": status.get("error"),
    }


def preprocess_image(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    max_side = 2600
    width, height = image.size
    largest_side = max(width, height)
    if largest_side > max_side:
        scale = max_side / largest_side
        image = image.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)
    rgb = np.array(image)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    enhanced = cv2.merge((enhanced_l, a_channel, b_channel))
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
    rgb = cv2.fastNlMeansDenoisingColored(rgb, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21)
    angle = estimate_skew_angle(rgb)
    if abs(angle) > 0.3:
        rgb = rotate_image(rgb, angle)
    return Image.fromarray(rgb).convert("RGB")


def estimate_skew_angle(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    inverted = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if coords.shape[0] < 100:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) > 7:
        return 0.0
    return float(angle)


def rotate_image(rgb: np.ndarray, angle: float) -> np.ndarray:
    height, width = rgb.shape[:2]
    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(rgb, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def is_pdf_upload(file_bytes: bytes, filename: str, content_type: str) -> bool:
    return (
        filename.endswith(".pdf")
        or content_type in {"application/pdf", "application/x-pdf"}
        or file_bytes.lstrip().startswith(b"%PDF")
    )


def write_upload_for_pipeline(file_bytes: bytes, filename: str, content_type: str, work_dir: Path):
    is_pdf = is_pdf_upload(file_bytes, filename, content_type)
    if is_pdf:
        input_path = work_dir / "upload.pdf"
        input_path.write_bytes(file_bytes)
        return input_path, True
    try:
        image = Image.open(BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to read image file") from exc
    input_path = work_dir / "upload.png"
    preprocess_image(image).save(input_path)
    return input_path, False


def run_ocr(input_path: Path):
    return ocr_engine.predict(
        str(input_path),
        use_layout_detection=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_ocr_for_image_block=True,
        format_block_content=True,
        merge_layout_blocks=True,
        max_new_tokens=2048,
    )


def normalize_predict_results(results: Any) -> list[Any]:
    if results is None:
        return []
    if isinstance(results, dict):
        return [results]
    if isinstance(results, (str, bytes)):
        return [results]
    try:
        return list(results)
    except TypeError:
        return [results]


def object_attr_or_call(value: Any, attr_name: str) -> Any:
    attr = getattr(value, attr_name, None)
    if callable(attr):
        try:
            return attr()
        except TypeError:
            return attr
    return attr


def unwrap_result_payload(value: Any) -> Any:
    if isinstance(value, dict) and isinstance(value.get("res"), dict):
        return value["res"]
    return value


def as_result_dict(value: Any) -> dict[str, Any] | None:
    value = unwrap_result_payload(value)
    return value if isinstance(value, dict) else None


def get_markdown(result: Any) -> dict[str, Any]:
    result_dict = as_result_dict(result)
    markdown = object_attr_or_call(result, "markdown")
    if isinstance(markdown, dict):
        return markdown
    if result_dict is not None:
        markdown = result_dict.get("markdown")
        if isinstance(markdown, dict):
            return markdown
    return {"markdown_texts": "", "markdown_images": {}}


def image_to_base64(image: Any) -> str | None:
    if not hasattr(image, "save"):
        return None
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def png_file_to_base64(image_path: Path) -> str:
    with Image.open(image_path) as image:
        return image_to_base64(image.convert("RGB")) or ""


def image_file_to_ollama_base64(image_path: Path) -> str:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        w, h = image.size
        if max(w, h) < 4000:
            image = image.resize((w * 2, h * 2), Image.Resampling.LANCZOS)
        with BytesIO() as buffer:
            image.save(buffer, format="PNG")
            return base64.b64encode(buffer.getvalue()).decode("ascii")


def pdf_to_page_images(pdf_path: Path, work_dir: Path) -> list[Path]:
    try:
        import fitz  # type: ignore[import-untyped]
    except ImportError as exc:
        raise HTTPException(status_code=500, detail="PyMuPDF is required for PDF OCR") from exc
    page_paths = []
    try:
        document = fitz.open(pdf_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to read PDF file") from exc
    with document:
        for index, page in enumerate(document):
            pix = page.get_pixmap(matrix=fitz.Matrix(4, 4), alpha=False)
            page_path = work_dir / f"page-{index + 1}.png"
            pix.save(page_path)
            page_paths.append(page_path)
    return page_paths


def _ollama_candidate_urls() -> list[str]:
    urls = [OLLAMA_CHAT_URL]
    parsed = urlparse(OLLAMA_CHAT_URL)
    base = f"{parsed.scheme}://{parsed.netloc}"
    path = parsed.path or ""
    candidates: list[str] = []

    if path.endswith("/api/chat"):
        candidates = [f"{base}/v1/chat/completions", f"{base}/v1/responses", f"{base}/v1/respond"]
    elif path.endswith("/v1"):
        candidates = [f"{base}/v1/chat/completions", f"{base}/v1/responses", f"{base}/v1/respond"]
    elif path.endswith("/v1/chat/completions"):
        candidates = [f"{base}/api/chat", f"{base}/v1/responses", f"{base}/v1/respond"]
    elif path.endswith("/v1/responses"):
        candidates = [f"{base}/api/chat", f"{base}/v1/chat/completions", f"{base}/v1/respond"]
    else:
        candidates = [f"{base}/api/chat", f"{base}/v1/chat/completions", f"{base}/v1/responses", f"{base}/v1/respond"]

    for url in candidates:
        if url not in urls:
            urls.append(url)
    return urls


def _ollama_response_text(data: Any) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        return data.strip()
    if isinstance(data, dict):
        if "output_text" in data and isinstance(data["output_text"], str):
            return data["output_text"].strip()

        message = data.get("message") or data.get("response") or data.get("output") or data.get("content")
        if isinstance(message, str):
            return message.strip()
        if isinstance(message, list):
            return "\n".join(_ollama_response_text(item) for item in message if item is not None).strip()
        if isinstance(message, dict):
            return _ollama_response_text(message)

        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            first_choice = choices[0]
            if isinstance(first_choice, dict):
                return _ollama_response_text(
                    first_choice.get("message")
                    or first_choice.get("content")
                    or first_choice.get("text")
                    or first_choice.get("output_text")
                )
            if isinstance(first_choice, str):
                return first_choice.strip()

        output = data.get("output")
        if isinstance(output, list):
            return "\n".join(_ollama_response_text(item) for item in output if item is not None).strip()
        if isinstance(output, str):
            return output.strip()

        if "text" in data and isinstance(data["text"], str):
            return data["text"].strip()

        return ""
    if isinstance(data, list):
        return "\n".join(_ollama_response_text(item) for item in data).strip()
    return str(data).strip()


def call_ollama_image(image_path: Path, page_number: int, page_count: int) -> str:
    system_prompt = "You are an OCR engine. Transcribe every visible character on the page exactly as written. Do not summarize, rewrite, translate or explain."
    user_prompt = (
        "Transcribe all text from this page completely. "
        "Include every word, number, punctuation mark, and line break. "
        "Keep all text exactly as written — do not skip any lines, do not summarize. "
        "Leave a blank line between each question/paragraph. "
        "If a character is unreadable, write [unclear]."
    )
    if page_count > 1:
        user_prompt += f" This is page {page_number} of {page_count}."
    payload = {
        "model": MODEL_ID,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt,
                "images": [image_file_to_ollama_base64(image_path)],
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0,
            "top_p": 0.1,
            "repeat_penalty": 1.15,
            "num_ctx": 32768,
        },
    }
    print(f"Sending Ollama request to: {OLLAMA_CHAT_URL}", flush=True)
    try:
        response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=300)
        print(f"Ollama response status: {response.status_code}", flush=True)
        if response.text:
            print(f"Ollama response body: {response.text[:500]}...", flush=True)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Ollama OCR request failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=502, detail="Ollama returned invalid JSON") from exc

    if data.get("error"):
        error_msg = data["error"]
        if "peg-native" in str(error_msg).lower():
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Ollama model '{MODEL_ID}' produced a format error: {error_msg}\n\n"
                    "This is a known compatibility issue with this GGUF model in Ollama/llama.cpp.\n"
                    "Try one of the following:\n"
                    "  1. Use a different vision model like 'qwen2.5vl:7b' (already installed on your server)\n"
                    "     Set PADDLEOCR_VL_MODEL_ID=qwen2.5vl:7b in your .env file\n"
                    "  2. Update Ollama to the latest version\n"
                    "  3. Re-pull the model: ollama pull AuditAid/PaddleOCR-VL-1.6-0.9B:latest"
                ),
            )
        raise HTTPException(status_code=502, detail=f"Ollama returned an error: {error_msg}")

    content = data.get("message", {}).get("content", "")
    if isinstance(content, list):
        content = "".join(str(item) for item in content)
    text = str(content).strip()

    instruction_leak_markers = (
        "instead of guessing",
        "transcribe this image",
        "return only text copied",
    )
    if any(marker in text.lower() for marker in instruction_leak_markers):
        raise HTTPException(
            status_code=502,
            detail=(
                "Ollama returned the OCR instructions instead of transcribing the image. "
                "Try a stronger vision model for Tamil handwriting, such as qwen2.5vl:7b."
            ),
        )
    return text


def _detect_visual_regions(image_path: Path) -> list[list[float]]:
    """Detect only real diagram/figure/sketch regions. Returns only non-text visual regions with unique strokes."""
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            return []
        h, w = image.shape[:2]
        total_area = h * w
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        candidates: list[tuple[float, list[float]]] = []

        # Strategy A: Large isolated blocks (only truly large non-text objects)
        blur = cv2.GaussianBlur(gray, (9, 9), 0)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        otsu = cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((15,15), np.uint8))
        cnts, _ = cv2.findContours(otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cw * ch
            if area < total_area * 0.08 or area > total_area * 0.7:
                continue
            ar = max(cw, ch) / max(min(cw, ch), 1)
            if ar > 3:
                continue
            candidates.append((area, [float(x), float(y), float(x+cw), float(y+ch)]))

        # Strategy B: Non-ruled-edge dense regions (true diagram strokes)
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)
        hlines = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        vlines = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
        horiz = cv2.morphologyEx(edges, cv2.MORPH_OPEN, hlines)
        vert = cv2.morphologyEx(edges, cv2.MORPH_OPEN, vlines)
        non_ruled = cv2.subtract(edges, cv2.add(horiz, vert))
        non_ruled = cv2.dilate(non_ruled, np.ones((9,9), np.uint8), iterations=2)
        nr_cnts, _ = cv2.findContours(non_ruled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in nr_cnts:
            x, y, cw, ch = cv2.boundingRect(cnt)
            area = cw * ch
            if area < total_area * 0.05 or area > total_area * 0.7:
                continue
            ar = max(cw, ch) / max(min(cw, ch), 1)
            if ar > 3:
                continue
            region_mask = non_ruled[y:y+ch, x:x+cw]
            density = np.count_nonzero(region_mask) / max(area, 1)
            if density > 0.08:
                candidates.append((area * (1 + density), [float(x), float(y), float(x+cw), float(y+ch)]))

        # Merge-and-score
        candidates.sort(key=lambda t: -t[0])
        kept = []
        for _, bbox in candidates:
            x1, y1, x2, y2 = bbox
            overlap = False
            for kb in kept:
                kx1, ky1, kx2, ky2 = kb
                ix1, iy1 = max(x1, kx1), max(y1, ky1)
                ix2, iy2 = min(x2, kx2), min(y2, ky2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2-ix1)*(iy2-iy1)
                    union = (x2-x1)*(y2-y1)+(kx2-kx1)*(ky2-ky1)-inter
                    if union > 0 and inter/union > 0.6:
                        overlap = True
                        break
            if not overlap:
                kept.append(bbox)

        kept.sort(key=lambda b: (round(b[1]/50)*50, round(b[0]/50)*50))
        return kept

    except Exception:
        return []


def build_ollama_page_response(page_number: int, text: str, image_path: Path | None = None):
    filtered_text = _strip_header_footer_lines(text)
    region = {
        "page": page_number,
        "region_type": "text",
        "label": "text",
        "bbox": [],
        "reading_order": 1,
        "confidence": None,
        "content": filtered_text,
        "is_header_footer": False,
        "cropped_image": None,
    }
    return {
        "page": page_number,
        "text": filtered_text,
        "markdown": filtered_text,
        "layout_blocks": [{"label": "text", "score": None, "bbox": []}],
        "regions": [region],
        "visualization_image": None,
        "raw": [{"markdown": text, "backend": "ollama", "model": MODEL_ID}],
    }


def normalize_markdown_images(markdown_images: dict[str, Any]) -> dict[str, str]:
    normalized = {}
    for key, value in markdown_images.items():
        if isinstance(value, str):
            normalized[key] = value
            continue
        encoded = image_to_base64(value)
        if encoded:
            normalized[key] = encoded
    return normalized


def to_json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def get_raw_result(result):
    output = []
    result_items = result if isinstance(result, (list, tuple)) else [result]
    for r in result_items:
        raw = object_attr_or_call(r, "json")
        if raw is None:
            raw = object_attr_or_call(r, "to_json")
        if isinstance(raw, dict):
            output.append(unwrap_result_payload(raw))
        elif isinstance(r, dict):
            output.append(unwrap_result_payload(r))
    return to_json_safe(output)


def markdown_text_from_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n\n".join(str(item) for item in value if item is not None)
    if isinstance(value, dict):
        for key in ("markdown_texts", "markdown_text", "text", "md_text"):
            text = markdown_text_from_value(value.get(key))
            if text:
                return text
    return ""


def extract_markdown_text(raw_result: list[dict[str, Any]]) -> str:
    markdown_parts = []
    for item in raw_result:
        item = as_result_dict(item)
        if item is None:
            continue
        markdown_text = markdown_text_from_value(item.get("markdown"))
        if markdown_text:
            markdown_parts.append(markdown_text)
            continue
        parsing_items = item.get("parsing_res_list", []) or []
        if not isinstance(parsing_items, list):
            parsing_items = []
        block_text = "\n\n".join(
            str(
                block.get("block_content")
                or block.get("content")
                or block.get("text")
                or ""
            ).strip()
            for block in parsing_items
            if isinstance(block, dict)
        ).strip()
        if block_text:
            markdown_parts.append(block_text)
            continue
        ocr_texts = item.get("rec_texts")
        if isinstance(ocr_texts, list):
            markdown_parts.append("\n".join(str(text) for text in ocr_texts))
    return "\n\n".join(part for part in markdown_parts if part).strip()


def extract_layout_blocks(raw_result: dict[str, Any]) -> list[dict[str, Any]]:
    raw_result = as_result_dict(raw_result)
    if raw_result is None:
        return []
    blocks = []
    layout_result = raw_result.get("layout_det_res", {})
    if not isinstance(layout_result, dict):
        layout_result = {}
    for box in layout_result.get("boxes", []) or []:
        if not isinstance(box, dict):
            continue
        blocks.append({
            "label": box.get("label", ""),
            "score": box.get("score"),
            "bbox": box.get("coordinate", []),
        })
    parsing_res_list = raw_result.get("parsing_res_list", [])
    for item in parsing_res_list or []:
        if not isinstance(item, dict):
            continue
        block = {
            "label": item.get("block_label", item.get("label", "")),
            "score": item.get("score"),
            "bbox": item.get("block_bbox", item.get("bbox", [])),
            "content": item.get("block_content", item.get("content", "")),
        }
        if block not in blocks:
            blocks.append(block)
    return blocks


HEADER_FOOTER_TEXT_PATTERN = re.compile(
    r"\b(?:page\s*(?:no|number)?|student\s*(?:id)?|roll\s*(?:no|number)?|register\s*(?:no|number)?|name|class|subject|date|signature|header|footer)\b",
    re.IGNORECASE,
)


def _normalize_bbox(bbox: Any) -> list[float]:
    if not isinstance(bbox, (list, tuple)):
        return []
    if len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox):
        return [float(v) for v in bbox]
    if all(isinstance(point, (list, tuple)) and len(point) >= 2 for point in bbox):
        xs = [float(point[0]) for point in bbox]
        ys = [float(point[1]) for point in bbox]
        return [min(xs), min(ys), max(xs), max(ys)]
    return []


def _normalize_label(value: Any) -> str:
    return str(value or "").strip().lower()


def _is_header_footer_block(block: dict[str, Any], page_height: float | None = None) -> bool:
    label = _normalize_label(block.get("label") or block.get("block_label"))
    if "header" in label or "footer" in label:
        return True
    content = str(block.get("content") or block.get("block_content") or block.get("text") or "").strip()
    if content and HEADER_FOOTER_TEXT_PATTERN.search(content):
        return True
    bbox = _normalize_bbox(block.get("bbox") or block.get("coordinate") or block.get("block_bbox"))
    if page_height and len(bbox) == 4:
        y1, y2 = bbox[1], bbox[3]
        if y2 / page_height < 0.12 or y1 / page_height > 0.88:
            return True
    return False


def _crop_region_image(image_path: Path, bbox: list[float]) -> str | None:
    if not bbox or image_path.suffix.lower() == ".pdf":
        return None
    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            width, height = image.size
            x1, y1, x2, y2 = [int(round(max(0, min(v, width if i % 2 == 0 else height)))) for i, v in enumerate(bbox)]
            if x2 <= x1 or y2 <= y1:
                return None
            cropped = image.crop((x1, y1, x2, y2))
            return image_to_base64(cropped)
    except Exception:
        return None


def _build_page_text_from_regions(regions: list[dict[str, Any]], page_height: float | None = None) -> str:
    text_blocks: list[str] = []
    for region in regions:
        if region.get("region_type") == "image" or region.get("region_type") == "diagram":
            continue
        if _is_header_footer_block(region, page_height):
            continue
        content = str(region.get("content") or "").strip()
        if not content:
            continue
        text_blocks.append(content)
    return "\n\n".join(text_blocks).strip()


def _region_type_from_label(label: str) -> str:
    normalized = _normalize_label(label)
    if "image" in normalized or "diagram" in normalized or "figure" in normalized:
        return "diagram"
    if "table" in normalized:
        return "table"
    if "formula" in normalized or "equation" in normalized:
        return "formula"
    if "heading" in normalized or "question" in normalized:
        return "heading"
    if "footer" in normalized or "header" in normalized:
        return "metadata"
    return "text"


def _build_regions_from_parsing(item: dict[str, Any], page_number: int, image_path: Path | None, page_height: float | None) -> dict[str, Any] | None:
    label = str(item.get("block_label") or item.get("label") or "").strip()
    bbox = _normalize_bbox(item.get("block_bbox") or item.get("bbox") or item.get("coordinate"))
    if not bbox:
        return None
    content = str(item.get("block_content") or item.get("content") or item.get("text") or "").strip()
    region_type = _region_type_from_label(label)
    cropped_image = None
    if image_path and region_type == "diagram":
        cropped_image = _crop_region_image(image_path, bbox)
    return {
        "page": page_number,
        "region_type": region_type,
        "label": label,
        "bbox": bbox,
        "reading_order": item.get("reading_order") or item.get("order") or 0,
        "confidence": item.get("score"),
        "content": content,
        "is_header_footer": _is_header_footer_block({"label": label, "content": content, "bbox": bbox}, page_height),
        "cropped_image": cropped_image,
    }


def draw_layout_visualization(image_path: Path, blocks: list[dict[str, Any]]) -> str | None:
    if image_path.suffix.lower() == ".pdf" or not blocks:
        return None
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception:
        return None
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()
    width, height = image.size
    line_width = max(2, min(width, height) // 450)
    palette = [
        (0, 220, 95),
        (255, 45, 45),
        (80, 120, 255),
        (255, 170, 0),
        (200, 70, 255),
        (0, 190, 210),
    ]
    for index, block in enumerate(blocks):
        bbox = block.get("bbox")
        if not isinstance(bbox, list) or len(bbox) < 4:
            continue
        if all(isinstance(v, (int, float)) for v in bbox[:4]):
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        elif all(isinstance(p, list) and len(p) >= 2 for p in bbox):
            xs = [float(p[0]) for p in bbox]
            ys = [float(p[1]) for p in bbox]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        else:
            continue
        color = palette[index % len(palette)]
        label = str(block.get("label") or "block")
        score = block.get("score")
        if isinstance(score, (int, float)):
            label = f"{label} {score:.2f}"
        draw.rectangle((x1, y1, x2, y2), outline=(*color, 255), width=line_width)
        draw.rectangle((x1, y1, x2, y2), fill=(*color, 28))
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_width = text_bbox[2] - text_bbox[0] + 8
        text_height = text_bbox[3] - text_bbox[1] + 6
        label_y = max(0, y1 - text_height)
        draw.rectangle((x1, label_y, x1 + text_width, label_y + text_height), fill=(*color, 230))
        draw.text((x1 + 4, label_y + 3), label, fill=(255, 255, 255, 255), font=font)
    return image_to_base64(image)


def build_page_response(page_number: int, result, image_path: Path | None = None):
    raw_result = get_raw_result(result)
    page_height = None
    if image_path and image_path.suffix.lower() != ".pdf":
        try:
            with Image.open(image_path) as page_image:
                page_height = float(page_image.height)
        except Exception:
            page_height = None
    layout_blocks = []
    regions: list[dict[str, Any]] = []
    for item in raw_result:
        item = as_result_dict(item)
        if item is None:
            continue
        if "layout_det_res" in item:
            layout_result = item.get("layout_det_res") or {}
            if not isinstance(layout_result, dict):
                layout_result = {}
            for box in layout_result.get("boxes", []) or []:
                if not isinstance(box, dict):
                    continue
                layout_blocks.append({
                    "label": box.get("label"),
                    "score": box.get("score"),
                    "bbox": _normalize_bbox(box.get("coordinate") or []),
                })
        parsing_items = item.get("parsing_res_list", []) or []
        if not isinstance(parsing_items, list):
            parsing_items = []
        for parsing_item in parsing_items:
            if not isinstance(parsing_item, dict):
                continue
            if parsing_item.get("block_label") or parsing_item.get("label"):
                region = _build_regions_from_parsing(parsing_item, page_number, image_path, page_height)
                if region:
                    regions.append(region)
                    if region not in layout_blocks:
                        layout_blocks.append({
                            "label": region["region_type"],
                            "score": region.get("confidence"),
                            "bbox": region["bbox"],
                        })
    text = _build_page_text_from_regions(regions, page_height)
    if not text:
        text = extract_markdown_text(raw_result)
    visualization = draw_layout_visualization(image_path, layout_blocks) if image_path else None
    return {
        "page": page_number,
        "text": text,
        "markdown": text,
        "layout_blocks": layout_blocks,
        "regions": regions,
        "visualization_image": visualization,
        "raw": raw_result,
    }


OCR_SCHEMA_VERSION = "1.1"
QUESTION_HEADER_PATTERN = re.compile(
    r"(?:^|\n)(?:\s*)(?:(?P<prefix>Q|MCQ|VSA|SA|LA)\s*[.\-:]?\s*)?"
    r"(?P<number>[IVXLCDM]+|[A-Za-z]+|\d+)"
    r"(?P<suffix>[a-zA-Z0-9]*)"
    r"(?:\s*\((?P<paren>[a-zA-Z0-9]+)\))?"
    r"(?:\s*[).\-:]\s+|\s+)"
)


def _build_question_id(prefix: str, number: str, suffix: str, paren: str) -> str:
    prefix = (prefix or "").strip().upper()
    number = str(number or "").strip()
    suffix = str(suffix or "").strip()
    paren = str(paren or "").strip()
    token = suffix or paren
    if prefix in {"MCQ", "VSA", "SA", "LA"}:
        return f"{prefix}-{number}" if number else prefix
    if prefix == "Q":
        return f"Q{number}{token.lower()}" if token else f"Q{number}" if number else "Q"
    if number.isdigit():
        return f"Q{number}{token.lower()}" if token else f"Q{number}"
    if re.fullmatch(r"[IVXLCDM]+", number.upper()):
        return f"{number.upper()}{token.lower()}" if token else number.upper()
    return f"{number.upper()}{token.lower()}" if token else number.upper()


def _extract_question_capture(match) -> tuple[str, str]:
    prefix = (match.group("prefix") or "").strip().upper()
    number = (match.group("number") or "").strip()
    suffix = (match.group("suffix") or "").strip()
    paren = (match.group("paren") or "").strip()
    question_id = _build_question_id(prefix, number, suffix, paren)
    question_number = number
    if paren:
        question_number = f"{question_number}({paren})"
    elif suffix and suffix.isalpha():
        question_number = f"{question_number}{suffix}"
    return question_id, question_number


def _infer_answer_page(answer_text: str, page_results: list[dict[str, Any]] | None) -> int | None:
    if not answer_text or not page_results:
        return None
    needle = str(answer_text).strip().lower()
    for page in page_results:
        if not isinstance(page, dict):
            continue
        page_text = str(page.get("text") or page.get("markdown") or "").lower()
        if needle and needle in page_text:
            page_number = page.get("page")
            if isinstance(page_number, (int, float)):
                return int(page_number)
    first_page = page_results[0].get("page") if page_results else None
    if isinstance(first_page, (int, float)):
        return int(first_page)
    return None


def _build_regions(page_results: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    for page in page_results or []:
        if not isinstance(page, dict):
            continue
        page_number = page.get("page")
        for block in page.get("layout_blocks") or []:
            if not isinstance(block, dict):
                continue
            regions.append(
                {
                    "region_type": str(block.get("label") or "text"),
                    "page": page_number,
                    "bbox": block.get("bbox"),
                    "reading_order": len(regions) + 1,
                    "confidence": block.get("score"),
                    "content": block.get("content") or "",
                }
            )
    return regions


def extract_structured_answers(
    raw_text: str,
    page_results: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    json_match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            questions = parsed.get("questions", [])
            if isinstance(questions, list):
                return [
                    {
                        "question_id": str(item.get("question_id") or item.get("question_number", "")),
                        "question_number": str(item.get("question_number") or item.get("question_id") or ""),
                        "answer": str(item.get("answer", "")),
                        "page": item.get("page") or _infer_answer_page(str(item.get("answer", "")), page_results),
                        "confidence": item.get("confidence"),
                        "region_type": item.get("region_type", "answer"),
                    }
                    for item in questions
                    if isinstance(item, dict)
                ]
        except json.JSONDecodeError:
            pass

    text = _normalize_ocr_text(raw_text)
    parsed_items: list[dict[str, str]] = []
    if _looks_like_numeric_answer_sheet(text):
        parsed_items = _parse_answer_sheet_items(text)
    if parsed_items:
        return [
            {
                "question_id": str(item.get("question_id") or ""),
                "question_number": str(item.get("question_number") or ""),
                "answer": str(item.get("answer") or "").strip(),
                "page": _infer_answer_page(str(item.get("answer") or ""), page_results),
                "confidence": None,
                "region_type": "answer",
            }
            for item in parsed_items
        ]

    padded = "\n" + text + "\n"
    matches = list(QUESTION_HEADER_PATTERN.finditer(padded))
    if not matches:
        stripped = text.strip()
        if not stripped:
            return []
        return [
            {
                "question_id": "",
                "question_number": "",
                "answer": stripped,
                "page": _infer_answer_page(stripped, page_results),
                "confidence": None,
                "region_type": "answer",
            }
        ]

    prefixed_matches = [m for m in matches if m.group("prefix")]
    if len(prefixed_matches) == 1 and matches[0] is prefixed_matches[0]:
        question_id, question_number = _extract_question_capture(matches[0])
        start = matches[0].end()
        content = padded[start:].strip()
        if content:
            return [
                {
                    "question_id": question_id,
                    "question_number": question_number,
                    "answer": content,
                    "page": _infer_answer_page(content, page_results),
                    "confidence": None,
                    "region_type": "answer",
                }
            ]

    answers: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, match in enumerate(matches):
        prefix = (match.group("prefix") or "").strip().upper()
        number = (match.group("number") or "").strip()
        suffix = (match.group("suffix") or "").strip()
        paren = (match.group("paren") or "").strip()
        if not prefix:
            previous_text = padded[: match.start()]
            after_blank_line = not previous_text or bool(re.search(r"\n\s*\n\Z", previous_text))
            is_subpart = bool(
                paren
                or (suffix and suffix.isalpha())
                or re.fullmatch(r"[IVXLCDM]+", number.upper())
            )
            if not after_blank_line and not is_subpart:
                continue

        question_id, question_number = _extract_question_capture(match)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(padded)
        content = padded[start:end].strip()
        if not content:
            continue
        if question_id and question_id in seen:
            continue
        seen.add(question_id)
        answers.append(
            {
                "question_id": question_id,
                "question_number": question_number,
                "answer": content,
                "page": _infer_answer_page(content, page_results),
                "confidence": None,
                "region_type": "answer",
            }
        )

    return answers if answers else [
        {
            "question_id": "",
            "question_number": "",
            "answer": text.strip(),
            "page": _infer_answer_page(text.strip(), page_results),
            "confidence": None,
            "region_type": "answer",
        }
    ] if text.strip() else []


TAMIL_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")


def _normalize_ocr_text(text: str) -> str:
    text = text or ""
    text = text.translate(TAMIL_DIGITS)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _looks_like_numeric_answer_sheet(text: str) -> bool:
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if len(lines) < 2:
        return False

    first_line = lines[0]
    first_header = QUESTION_HEADER_PATTERN.match(first_line)
    if first_header and first_header.group("prefix"):
        return False

    top_level = re.compile(r"^\s*(?P<question_number>\d+)\s*[\)\.:\-]\s*(?P<rest>.*)$")
    choice_label = re.compile(r"^\s*(?P<question_id>[A-Za-z][A-Za-z0-9]{0,2})\s*[\)\.:\-]\s*(?P<answer>.*)$")

    has_numeric_marker = any(top_level.match(line) for line in lines)
    if has_numeric_marker:
        return True

    for index, line in enumerate(lines):
        if choice_label.match(line):
            if any(top_level.match(other) for other in lines[index + 1 :]):
                return True
    return False


def _parse_answer_sheet_items(text: str) -> list[dict[str, str]]:
    lines = [line.rstrip() for line in str(text).splitlines()]

    if not lines:
        return []

    top_level = re.compile(r"^\s*(?P<question_number>\d+)\s*[\)\.:\-]\s*(?P<rest>.*)$")
    choice_label = re.compile(r"^\s*(?P<question_id>[A-Za-z][A-Za-z0-9]{0,2})\s*[\)\.:\-]\s*(?P<answer>.*)$")

    items: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    pending_default_number = "1"

    for line in lines:
        if not line.strip():
            continue

        top_match = top_level.match(line)
        if top_match:
            if current is not None:
                items.append(current)
            qnum = top_match.group("question_number")
            pending_default_number = qnum
            rest = top_match.group("rest").strip()
            qid = ""
            answer = rest
            if rest:
                label_match = choice_label.match(rest)
                if label_match:
                    qid = label_match.group("question_id").strip()
                    answer = label_match.group("answer").strip()
            if not qid:
                qid = f"Q{qnum}"
            current = {
                "question_number": qnum,
                "question_id": qid,
                "answer": answer,
            }
            continue

        if current is None:
            label_match = choice_label.match(line)
            if label_match:
                qid = label_match.group("question_id").strip()
                answer = label_match.group("answer").strip()
                current = {
                    "question_number": pending_default_number,
                    "question_id": qid,
                    "answer": answer,
                }
                continue
            if line.strip().isdigit():
                current = {
                    "question_number": line.strip(),
                    "question_id": f"Q{line.strip()}",
                    "answer": "",
                }
                continue

        if current is not None:
            continuation = line.strip()
            if continuation:
                if current.get("answer"):
                    current["answer"] = f"{current['answer']} {continuation}".strip()
                else:
                    current["answer"] = continuation

    if current is not None:
        items.append(current)

    return [item for item in items if item.get("answer")]


def _strip_header_footer_lines(text: str) -> str:
    if not text:
        return ""
    lines: list[str] = []
    for line in str(text).splitlines():
        trimmed = line.strip()
        if not trimmed:
            lines.append("")
            continue
        if HEADER_FOOTER_TEXT_PATTERN.match(trimmed) and len(trimmed) < 80:
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def _extract_full_question_id(match) -> str:
    """Return the full question id as written in the OCR text, e.g. MCQ-1, VSA-2, LA-1, Q1, 1a."""
    prefix_map = {"Q": "Q", "MCQ": "MCQ", "VSA": "VSA", "SA": "SA", "LA": "LA"}
    raw = match.group(0).strip()
    parts = raw.split(None, 1)
    first = parts[0] if parts else raw
    up = first.upper().lstrip()
    for label, mapped in prefix_map.items():
        if up.startswith(label):
            num = match.group(1)
            return f"{mapped}-{num}" if not num.startswith(label) else num
    return match.group(1)


def split_plain_text_answers(raw_text: str) -> list[dict[str, str]]:
    text = _normalize_ocr_text(raw_text)
    padded = "\n" + text + "\n"
    q_pattern = re.compile(
        r"(?:^|\n)(?:\s*)((?:(?:Q|MCQ|VSA|SA|LA)\s*[.\-:]?\s*)?\d+[a-zA-Z]?(?:\([a-zA-Z0-9]+\))?)\s*[).\-:]\s+"
    )
    matches = list(q_pattern.finditer(padded))
    if not matches:
        stripped = text.strip()
        return [{"question_id": "", "answer": stripped}] if stripped else []

    answers = []
    seen: set[str] = set()
    for index, match in enumerate(matches):
        qid = _extract_full_question_id(match)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(padded)
        content = padded[start:end].strip()
        if not content:
            continue
        if qid in seen:
            continue
        seen.add(qid)
        answers.append({
            "question_id": qid,
            "answer": content,
        })

    return answers if answers else ([{"question_id": "", "answer": text.strip()}] if text.strip() else [])


def extract_labeled_id(raw_text: str, label: str, default: str) -> str:
    pattern = re.compile(
        rf"(?im)^\s*{re.escape(label)}\s*(?:id)?\s*[:#-]?\s*([A-Za-z0-9_-]+)\b"
    )
    match = pattern.search(raw_text)
    return match.group(1).strip() if match else default


def extract_roll_number(raw_text: str) -> str:
    patterns = (
        r"(?im)^\s*(?:roll\s*(?:number|no|#)?|register\s*(?:number|no)|reg\s*(?:number|no)?)\s*[:#-]?\s*([A-Za-z0-9_-]+)\b",
        r"(?im)\b(?:roll\s*(?:number|no|#)?|register\s*(?:number|no)|reg\s*(?:number|no)?)\s*[:#-]?\s*([A-Za-z0-9_-]+)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, raw_text or "")
        if match:
            return match.group(1).strip()
    return ""


def build_assignment_json(
    raw_text: str,
    structured_answers: list[dict[str, Any]],
    student_id: str = "",
    page_results: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    answers = []
    for item in structured_answers:
        qid = str(item.get("question_id") or "").strip()
        if not qid:
            qn = str(item.get("question_number", "")).strip()
            qid = qn if qn.upper().startswith(("Q", "MCQ", "VSA", "SA", "LA")) else f"Q{qn}" if qn else ""
        answer_text = str(item.get("answer") or "").strip()
        page = item.get("page")
        if page is None:
            page = _infer_answer_page(answer_text, page_results)
        answers.append(
            {
                "question_id": qid,
                "question_number": str(item.get("question_number") or qid or "").strip(),
                "answer": answer_text,
                "page": page,
                "confidence": item.get("confidence"),
                "region_type": item.get("region_type", "answer"),
            }
        )
    metadata = {
        "schema_version": OCR_SCHEMA_VERSION,
        "student_id": student_id or extract_labeled_id(raw_text, "student", ""),
        "roll_number": extract_roll_number(raw_text),
        "page_count": len(page_results or []),
        "question_count": len(answers),
        "source": "paddleocr_vl",
        "page_references": [page.get("page") for page in page_results or [] if isinstance(page, dict)],
    }
    return {
        "student_id": student_id or extract_labeled_id(raw_text, "student", ""),
        "roll_number": extract_roll_number(raw_text),
        "answers": answers,
        "schema_version": OCR_SCHEMA_VERSION,
        "metadata": metadata,
        "regions": _build_regions(page_results),
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": MODEL_ID,
        "vl_backend": VL_BACKEND,
        "vl_server_url": VL_SERVER_URL,
        "ollama_chat_url": OLLAMA_CHAT_URL,
    }


from fastapi import Body


@app.post("/assignment/create")
async def assignment_create(payload: dict[str, Any] = Body(...)):
    try:
        data = payload or {}
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object.")
        assignment_id = str(
            data.get("assignment_id")
            or data.get("id")
            or data.get("assignmentId")
            or data.get("assignment", {}).get("assignment_id")
            or data.get("assessment", {}).get("assessmentMeta", {}).get("title")
            or f"ASSIGN_{int(time.time()*1000)}"
        )
        raw_questions = data.get("questions")
        if not raw_questions:
            nested = data.get("assessment") or data.get("data") or data.get("payload") or {}
            raw_questions = nested.get("questions") or nested.get("mcq") or nested.get("shortAnswer") or nested.get("longAnswer") or nested.get("veryShortAnswer")
        if not isinstance(raw_questions, list):
            raw_questions = [raw_questions] if raw_questions else []
        questions = []
        for item in raw_questions:
            if not isinstance(item, dict):
                continue
            text = item.get("question") or item.get("question_text") or item.get("text") or item.get("q") or ""
            rubrics = item.get("rubrics") or item.get("rubric") or item.get("criteria") or []
            if isinstance(rubrics, dict):
                rubrics = [rubrics]
            questions.append({
                "question_id": item.get("question_id") or item.get("question_number") or item.get("id"),
                "question": str(text),
                "max_marks": item.get("max_marks") or item.get("marks") or item.get("max_score"),
            })
        normalized = {
            "assignment_id": assignment_id,
            "title": data.get("title") or data.get("assessment", {}).get("title"),
            "subject": data.get("subject") or data.get("class") or data.get("class_name"),
            "questions": questions,
        }
        saved = create_assignment(AssignmentCreate(**normalized))
        return saved
    except Exception as exc:
        raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc


@app.post("/answer-key/upload")
async def answer_key_upload(payload: AnswerKeyUpload):
    return upload_answer_key(payload)


@app.post("/evaluation/map")
async def evaluation_map(payload: EvaluationMapRequest):
    return map_evaluation(payload)


@app.get("/evaluation/{student_id}/{assignment_id}")
async def evaluation_get(student_id: str, assignment_id: str):
    return get_evaluation_mapping(student_id, assignment_id)


from fastapi import Body


@app.post("/assignment/upload")
async def assignment_upload(payload: dict[str, Any] = Body(...)):
    try:
        data = payload or {}
        if not isinstance(data, dict):
            raise ValueError("Request body must be a JSON object.")

        assignment_id = data.get("assignment_id") or data.get("id") or data.get("assignmentId") or f"ASSIGN_{int(time.time()*1000)}"
        if not assignment_id:
            raise ValueError("assignment_id is required")

        raw_questions = data.get("questions")
        if not raw_questions:
            raw_questions = data.get("question")
        if not raw_questions:
            nested = data.get("data") or data.get("payload") or {}
            raw_questions = nested.get("questions") or nested.get("question")
        if not raw_questions:
            assessment = data.get("assessment")
            if isinstance(assessment, dict):
                raw_questions = []
                for section in ("mcq", "shortAnswer", "longAnswer", "veryShortAnswer"):
                    section_questions = assessment.get(section)
                    if isinstance(section_questions, list):
                        raw_questions.extend(section_questions)
        if not isinstance(raw_questions, list):
            raw_questions = [raw_questions] if raw_questions else []

        questions = []
        for item in raw_questions:
            if not isinstance(item, dict):
                continue
            question = (
                item.get("question")
                or item.get("question_text")
                or item.get("text")
                or item.get("q")
                or ""
            )
            answer_key = (
                item.get("answer_key")
                or item.get("expected_answer")
                or item.get("answer")
                or item.get("model_answer")
                or ""
            )
            rubrics = (
                item.get("rubrics")
                or item.get("rubric")
                or item.get("criteria")
                or []
            )
            if isinstance(rubrics, dict):
                rubrics = [rubrics]
            if not isinstance(rubrics, list):
                rubrics = []
            questions.append(
                {
                    "question_id": item.get("question_id") or item.get("question_number") or item.get("id"),
                    "question": str(question),
                    "question_number": item.get("question_number") or item.get("question_id") or item.get("id"),
                    "answer_key": str(answer_key),
                    "rubrics": rubrics,
                    "max_marks": item.get("max_marks") or item.get("marks") or item.get("max_score"),
                }
            )

        if not questions:
            raise ValueError("At least one question is required")

        normalized = {
            "assignment_id": str(assignment_id),
            "class_name": data.get("class") or data.get("class_name") or data.get("grade"),
            "subject": data.get("subject"),
            "questions": questions,
        }
        from evaluation.storage import save_assignment
        saved = save_assignment(normalized)
        return saved
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _safe_detail(value: Any) -> str:
    try:
        return str(value)
    except Exception:
        return "Unexpected evaluation error"


@app.post("/evaluation/run")
async def evaluation_run(payload: EvaluationRequest):
    try:
        print(f"[EVALUATION] run start payload={payload.model_dump()}", flush=True)
        result = evaluate_assignment(payload)
        print("[EVALUATION] run complete", flush=True)
        return result
    except ValueError as exc:
        print(f"[EVALUATION] run client error: {_safe_detail(exc)}", flush=True)
        raise HTTPException(status_code=400, detail=_safe_detail(exc)) from exc
    except Exception as exc:
        print(f"[EVALUATION] run server error: {type(exc).__name__} {_safe_detail(exc)}", flush=True)
        raise HTTPException(status_code=500, detail=_safe_detail(exc)) from exc


@app.get("/evaluation/result/{student_id}/{assignment_id}")
async def evaluation_result(student_id: str, assignment_id: str):
    try:
        from evaluation.storage import get_evaluation
        result = get_evaluation(student_id, assignment_id)
        if not result:
            raise HTTPException(status_code=404, detail="Evaluation result not found")
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/evaluation/question/{student_id}/{assignment_id}/{question_id}")
async def evaluation_question_detail(student_id: str, assignment_id: str, question_id: str):
    try:
        from evaluation.storage import get_question_evaluation
        record = get_question_evaluation(student_id, assignment_id, question_id)
        if not record:
            raise HTTPException(status_code=404, detail="Question evaluation not found")
        return record
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ocr")
async def ocr(
    file: UploadFile = File(...),
    student_id: str = Form(""),
):
    start_time = time.perf_counter()
    request_id = f"ocr_{int(start_time * 1000)}"
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    filename = (file.filename or "").lower()
    content_type = (file.content_type or "").lower()
    with TemporaryDirectory() as temp_dir:
        work_dir = Path(temp_dir)
        print(f"OCR request received: {file.filename or 'upload'}", flush=True)
        input_path, is_pdf = write_upload_for_pipeline(file_bytes, filename, content_type, work_dir)
        if VL_BACKEND == "ollama":
            page_paths = pdf_to_page_images(input_path, work_dir) if is_pdf else [input_path]
            print(f"OCR input prepared: {len(page_paths)} page(s)", flush=True)
            page_results = []
            for index, page_path in enumerate(page_paths):
                page_number = index + 1
                print(f"Extracting page {page_number}/{len(page_paths)}...", flush=True)
                page_text = ""
                for attempt in range(3):
                    try:
                        page_text = call_ollama_image(page_path, page_number, len(page_paths))
                        break
                    except HTTPException as exc:
                        if attempt == 2:
                            print(
                                f"Page {page_number} failed after {attempt + 1} attempts: {exc.detail}. "
                                f"Skipping page.",
                                flush=True,
                            )
                            break
                        print(
                            f"Page {page_number} attempt {attempt + 1} failed: {exc.detail}. "
                            f"Retrying...",
                            flush=True,
                        )
                page_result = build_ollama_page_response(page_number, page_text, page_path)
                page_results.append(page_result)
                partial_md = "\n\n".join(
                    page["markdown"] for page in page_results
                )
                structured_answers = extract_structured_answers(partial_md, page_results=page_results)
                ocr_progress[request_id] = {
                    "status": "processing",
                    "pages_done": len(page_results),
                    "pages_total": len(page_paths),
                    "text": partial_md,
                    "structured_answers": structured_answers,
                }
                print(
                    f"Page {page_number}/{len(page_paths)} parsed "
                    f"({len(page_text)} characters)",
                    flush=True,
                )
                # Save partial result after each page to avoid data loss
                try:
                    from evaluation.storage import save_stage_result
                    save_stage_result(
                        "ocr_partial",
                        {
                            "key": f"{int(start_time * 1000)}::partial",
                            "stage": "ocr_partial",
                            "student_id": student_id.strip(),
                            "assignment_id": "",
                            "filename": file.filename or "upload",
                            "raw_text": partial_md,
                            "pages_done": len(page_results),
                            "pages_total": len(page_paths),
                            "debug": {"pages": page_results},
                        },
                    )
                except Exception as exc:
                    print(f"Partial save failed: {exc}", flush=True)
        else:
            try:
                print("Running PaddleOCR-VL document parsing...", flush=True)
                results = normalize_predict_results(run_ocr(input_path))
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"OCR failed: {exc}") from exc
            if not results:
                raise HTTPException(status_code=500, detail="OCR returned no results")
            print(f"OCR returned {len(results)} page result(s)", flush=True)
            page_results = [
                build_page_response(index + 1, result, input_path if index == 0 else None)
                for index, result in enumerate(results)
            ]
        markdown_text = "\n\n".join(page["markdown"] for page in page_results)
        structured_answers = extract_structured_answers(markdown_text, page_results=page_results)
        assignment_json = build_assignment_json(
            markdown_text,
            structured_answers,
            student_id.strip(),
            page_results=page_results,
        )
        print(
            f"OCR complete: {len(page_results)} page(s), "
            f"{len(structured_answers)} structured answer(s), "
            f"{time.perf_counter() - start_time:.2f}s",
            flush=True,
        )
        debug_response = {
            "text": markdown_text,
            "raw_text": markdown_text,
            "markdown": markdown_text,
            "markdown_source": markdown_text,
            "assignment": assignment_json,
            "json_output": assignment_json,
            "structured_answers": structured_answers,
            "layout_blocks": [
                block for page in page_results for block in page["layout_blocks"]
            ],
            "visualization_image": next(
                (
                    page["visualization_image"]
                    for page in page_results
                    if page.get("visualization_image")
                ),
                None,
            ),
            "input_image": None if is_pdf else png_file_to_base64(input_path),
            "pages": page_results,
            "metadata": {
                "model": MODEL_ID,
                "mode": "ollama" if VL_BACKEND == "ollama" else "document_parsing",
                "input_type": "pdf" if is_pdf else "image",
                "pages": len(page_results),
                "processing_time": round(time.perf_counter() - start_time, 3),
            },
        }
        try:
            from evaluation.storage import save_stage_result
            save_stage_result(
                "ocr_results",
                {
                    "key": f"{assignment_json.get('student_id') or 'unknown'}::ocr::{int(start_time * 1000)}",
                    "stage": "ocr_raw",
                    "student_id": assignment_json.get("student_id") or "",
                    "assignment_id": "",
                    "filename": file.filename or "upload",
                    "raw_text": markdown_text,
                    "debug": debug_response,
                },
            )
            save_stage_result(
                "structured_answers",
                {
                    "key": f"{assignment_json.get('student_id') or 'unknown'}::structured::{int(start_time * 1000)}",
                    "stage": "answer_structuring",
                    "student_id": assignment_json.get("student_id") or "",
                    "assignment_id": "",
                    "roll_number": assignment_json.get("roll_number") or "",
                    "answers": assignment_json.get("answers") or [],
                },
            )
        except Exception as exc:
            print(f"OCR stage storage failed: {exc}", flush=True)
    return {
        **debug_response,
        "structured_answers": structured_answers,
        "assignment": assignment_json,
        "json_output": assignment_json,
    }
