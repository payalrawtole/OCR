import base64
import json
import os
import re
import requests
import time
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import Field
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageDraw, ImageFont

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

from paddleocr import PaddleOCRVL

MODEL_ID = os.environ.get("PADDLEOCR_VL_MODEL_ID", "AuditAid/PaddleOCR-VL-1.6-0.9B:latest")
VL_BACKEND = os.environ.get("PADDLEOCR_VL_BACKEND", "ollama")
# Default Ollama server URL. Ollama typically runs on port 11434.
VL_SERVER_URL = os.environ.get(
    "PADDLEOCR_VL_SERVER_URL",
    "http://192.168.1.82:11434/v1",
)
OLLAMA_CHAT_URL = os.environ.get("OLLAMA_CHAT_URL", "http://192.168.1.82:11434/api/chat")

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

ocr_engine = None
if VL_BACKEND != "ollama":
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

print("MODEL READY")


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
        with BytesIO() as buffer:
            image.save(buffer, format="JPEG", quality=92)
            return base64.b64encode(buffer.getvalue()).decode("ascii")


def pdf_to_page_images(pdf_path: Path, work_dir: Path) -> list[Path]:
    try:
        import fitz
    except ImportError as exc:
        raise HTTPException(status_code=500, detail="PyMuPDF is required for PDF OCR") from exc
    page_paths = []
    try:
        document = fitz.open(pdf_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Unable to read PDF file") from exc
    with document:
        for index, page in enumerate(document):
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            page_path = work_dir / f"page-{index + 1}.jpg"
            pix.save(page_path)
            page_paths.append(page_path)
    return page_paths


def call_ollama_image(image_path: Path, page_number: int, page_count: int) -> str:
    system_prompt = (
        "You are an OCR engine. Return only text copied from the image. "
        "Never explain the task. Never repeat these instructions. "
        "Never translate, romanize, summarize, or invent text. Layout rule: "
        "if a numbered item begins at the far left margin of the page and starts a new question, "
        "write it as Q. N) (for example Q. 1) ...). If a numbered item is indented or positioned on "
        "the right side of the margin and belongs to the previous question, write it as N) ... "
        "without the Q. prefix."
    )
    user_prompt = (
        "Transcribe this image exactly. It may contain Tamil handwriting. "
        "Keep Tamil characters as Tamil Unicode. Do not output English words or numbers "
        "unless those exact English words or numbers are visible in the image. "
        "Keep line breaks and bullet marks. If a small part is unreadable, write [unclear]."
    )
    if page_count > 1:
        user_prompt += f" This is page {page_number} of {page_count}. Extract only this page."
    payload = {
        "model": MODEL_ID,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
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
        },
    }
    print(f"Sending Ollama request to: {OLLAMA_CHAT_URL}", flush=True)
    try:
        response = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=1200)
        print(
            f"Ollama response status: {response.status_code}",
            flush=True,
        )
        if response.text:
            print(f"Ollama response body: {response.text}", flush=True)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as exc:
        body = getattr(getattr(exc, "response", None), "text", "")
        detail = f" Ollama response: {body}" if body else ""
        raise HTTPException(status_code=502, detail=f"Ollama OCR request failed: {exc}.{detail}") from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=502, detail="Ollama returned invalid JSON") from exc
    if data.get("error"):
        raise HTTPException(status_code=502, detail=f"Ollama returned an error: {data['error']}")
    content = data.get("message", {}).get("content", "")
    if isinstance(content, list):
        content = "".join(str(item) for item in content)
    text = str(content).strip()
    instruction_leak_markers = (
        "write [unclear]",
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


def build_ollama_page_response(page_number: int, text: str, image_path: Path | None = None):
    return {
        "page": page_number,
        "text": text,
        "markdown": text,
        "layout_blocks": [],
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
    layout_blocks = []
    for item in raw_result:
        item = as_result_dict(item)
        if item is None:
            continue
        if "layout_det_res" in item:
            layout_result = item.get("layout_det_res") or {}
            if not isinstance(layout_result, dict):
                layout_result = {}
            for box in layout_result.get("boxes", []):
                if not isinstance(box, dict):
                    continue
                layout_blocks.append({
                    "label": box.get("label"),
                    "score": box.get("score"),
                    "bbox": box.get("coordinate"),
                })
        for block in extract_layout_blocks(item):
            if block not in layout_blocks:
                layout_blocks.append(block)
    text = extract_markdown_text(raw_result)
    if not text:
        text = markdown_text_from_value(get_markdown(result))
    visualization = draw_layout_visualization(image_path, layout_blocks) if image_path else None
    return {
        "page": page_number,
        "text": text,
        "markdown": text,
        "layout_blocks": layout_blocks,
        "visualization_image": visualization,
        "raw": raw_result,
    }


def extract_structured_answers(raw_text: str) -> list[dict[str, str]]:
    json_match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            questions = parsed.get("questions", [])
            if isinstance(questions, list):
                return [
                    {
                        "question_id": str(item.get("question_id") or item.get("question_number", "")),
                        "answer": str(item.get("answer", "")),
                    }
                    for item in questions
                    if isinstance(item, dict)
                ]
        except json.JSONDecodeError:
            pass
    return split_plain_text_answers(raw_text)


TAMIL_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")


def _normalize_ocr_text(text: str) -> str:
    text = text or ""
    text = text.translate(TAMIL_DIGITS)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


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
    structured_answers: list[dict[str, str]],
    student_id: str = "",
) -> dict[str, Any]:
    answers = []
    for item in structured_answers:
        qid = str(item.get("question_id") or "").strip()
        if not qid:
            qn = str(item.get("question_number", "")).strip()
            qid = qn if qn.upper().startswith(("Q", "MCQ", "VSA", "SA", "LA")) else f"Q{qn}" if qn else ""
        answers.append({
            "question_id": qid,
            "answer": str(item.get("answer") or "").strip(),
        })
    return {
        "student_id": student_id or extract_labeled_id(raw_text, "student", ""),
        "roll_number": extract_roll_number(raw_text),
        "answers": answers,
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
                page_text = call_ollama_image(page_path, page_number, len(page_paths))
                page_results.append(
                    build_ollama_page_response(page_number, page_text, page_path)
                )
                print(
                    f"Page {page_number}/{len(page_paths)} parsed "
                    f"({len(page_text)} characters)",
                    flush=True,
                )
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
        structured_answers = extract_structured_answers(markdown_text)
        assignment_json = build_assignment_json(markdown_text, structured_answers, student_id.strip())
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
