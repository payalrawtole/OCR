#!/usr/bin/env python3
"""
Benchmark Script: Compare OCR Models & Preprocessing Variants
===============================================================

Usage:
    python3 benchmark_models.py <path_to_pdf_file>

What it does:
    1. For each model × preprocessing variant combination:
       - Updates .env with the model name
       - Patches backend.py for the variant
       - Restarts the backend server
       - Sends the PDF for OCR
       - Records all metrics
    2. Generates an HTML report with comparison tables

Requirements: Python 3.8+, requests, psutil (optional for clean restart)
"""

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
import signal
from pathlib import Path
from urllib.parse import urlparse
from datetime import datetime
from io import BytesIO

# ============================================================
# CONFIGURATION
# ============================================================

# Paths
ROOT_DIR = Path(__file__).resolve().parent
BACKEND_PY = ROOT_DIR / "backend.py"
ENV_FILE = ROOT_DIR / "PaddleOCR-VL_Online_Demo" / ".env"
BACKEND_PY_BACKUP = ROOT_DIR / "backend.py.benchmark_backup"
ENV_FILE_BACKUP = ROOT_DIR / "PaddleOCR-VL_Online_Demo" / ".env.benchmark_backup"
RESULTS_FILE = ROOT_DIR / "benchmark_results.json"

# Server
BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = 8000
BACKEND_URL = f"http://{BACKEND_HOST}:{BACKEND_PORT}"
HEALTH_URL = f"{BACKEND_URL}/health"
OCR_URL = f"{BACKEND_URL}/ocr"

# Models to test
MODELS = [
    "qwen2.5vl:7b",
    "deepseek-ocr:3b",
    "AuditAid/PaddleOCR-VL-1.6-0.9B:latest",
]

# Preprocessing variants
# Each variant defines which steps are active
VARIANTS = {
    "V0-Full": {
        "desc": "CLAHE + Denoise + SkewFix + 2xUpscale + PNG",
        "clahe": True,
        "denoise": True,
        "skew_fix": True,
        "upscale_2x": True,
        "image_format": "PNG",
    },
    "V1-Minimal": {
        "desc": "RGB only + PNG, no preprocessing",
        "clahe": False,
        "denoise": False,
        "skew_fix": False,
        "upscale_2x": False,
        "image_format": "PNG",
    },
    "V2-UpscaleOnly": {
        "desc": "2xUpscale + PNG, no CLAHE/Denoise/SkewFix",
        "clahe": False,
        "denoise": False,
        "skew_fix": False,
        "upscale_2x": True,
        "image_format": "PNG",
    },
}


# ============================================================
# HELPER: Server Management
# ============================================================

def find_backend_pid():
    """Find PID of running uvicorn backend process."""
    import psutil
    for proc in psutil.process_iter(['pid', 'cmdline']):
        try:
            cmdline = proc.info.get('cmdline') or []
            cmd_str = ' '.join(cmdline)
            if 'uvicorn' in cmd_str and 'backend:app' in cmd_str:
                return proc.info['pid']
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return None


def stop_backend():
    """Stop the running backend server."""
    pid = find_backend_pid()
    if pid:
        print(f"  Stopping backend (PID {pid})...")
        os.kill(pid, signal.SIGTERM)
        time.sleep(2)
        # Force kill if still running
        try:
            os.kill(pid, 0)  # Check if alive
            os.kill(pid, signal.SIGKILL)
            time.sleep(1)
        except OSError:
            pass
        print("  Backend stopped.")


def start_backend():
    """Start the backend server and wait for it to be ready."""
    print("  Starting backend...")
    process = subprocess.Popen(
        ["uvicorn", "backend:app", "--host", BACKEND_HOST, "--port", str(BACKEND_PORT)],
        cwd=ROOT_DIR,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Wait for health endpoint
    for attempt in range(60):
        time.sleep(2)
        try:
            import requests
            resp = requests.get(HEALTH_URL, timeout=5)
            if resp.status_code == 200:
                print(f"  Backend ready (PID {process.pid}).")
                return process
        except requests.exceptions.RequestException:
            pass
    print("  ERROR: Backend did not start in time!")
    return None


def restart_backend():
    """Stop and restart backend."""
    stop_backend()
    time.sleep(1)
    return start_backend()


# ============================================================
# HELPER: Config Management
# ============================================================

def backup_files():
    """Backup current backend.py and .env."""
    if BACKEND_PY.exists():
        shutil.copy2(BACKEND_PY, BACKEND_PY_BACKUP)
    if ENV_FILE.exists():
        shutil.copy2(ENV_FILE, ENV_FILE_BACKUP)


def restore_files():
    """Restore backend.py and .env from backup."""
    if BACKEND_PY_BACKUP.exists():
        shutil.copy2(BACKEND_PY_BACKUP, BACKEND_PY)
        BACKEND_PY_BACKUP.unlink()
    if ENV_FILE_BACKUP.exists():
        shutil.copy2(ENV_FILE_BACKUP, ENV_FILE)
        ENV_FILE_BACKUP.unlink()


def set_model(model_name):
    """Update .env file with model name."""
    if not ENV_FILE.exists():
        print(f"  ERROR: .env file not found at {ENV_FILE}")
        return False
    with open(ENV_FILE, "r") as f:
        content = f.read()
    if "PADDLEOCR_VL_MODEL_ID=" in content:
        content = re.sub(
            r"PADDLEOCR_VL_MODEL_ID=.*",
            f"PADDLEOCR_VL_MODEL_ID={model_name}",
            content,
        )
    else:
        content += f"\nPADDLEOCR_VL_MODEL_ID={model_name}\n"
    with open(ENV_FILE, "w") as f:
        f.write(content)
    print(f"  Model set to: {model_name}")
    return True


def apply_variant(variant_name, variant_config):
    """
    Modify backend.py to match the preprocessing variant.
    We replace the preprocess_image function and image_file_to_ollama_base64
    with variant-specific versions using marker comments.
    """
    with open(BACKEND_PY, "r") as f:
        content = f.read()

    # Replace preprocess_image function
    new_preprocess = _generate_preprocess_function(variant_config)
    # Find the preprocess_image function in content
    start_marker = "def preprocess_image(image: Image.Image) -> Image.Image:"
    # Find where it starts and extract until the next function definition
    start_idx = content.find(start_marker)
    if start_idx == -1:
        print("  WARNING: Could not find preprocess_image in backend.py")
        return False
    
    # Find end of function (next 'def ' at same indentation level)
    rest = content[start_idx + len(start_marker):]
    lines = rest.split('\n')
    end_idx = start_idx + len(start_marker)
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if i > 0 and stripped.startswith('def ') and not stripped.startswith('def preprocess_image'):
            end_idx = start_idx + len(start_marker) + sum(len(l) + 1 for l in lines[:i])
            break
    
    content = content[:start_idx] + new_preprocess + content[end_idx:]

    # Replace image_file_to_ollama_base64 function
    new_encode = _generate_encode_function(variant_config)
    start_marker = "def image_file_to_ollama_base64(image_path: Path) -> str:"
    start_idx = content.find(start_marker)
    if start_idx == -1:
        print("  WARNING: Could not find image_file_to_ollama_base64 in backend.py")
        return False
    
    rest = content[start_idx + len(start_marker):]
    lines = rest.split('\n')
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if i > 0 and stripped.startswith('def ') and not stripped.startswith('def image_file_to_ollama_base64'):
            break
    else:
        i = len(lines) - 1
    end_idx = start_idx + len(start_marker) + sum(len(l) + 1 for l in lines[:i])
    
    content = content[:start_idx] + new_encode + content[end_idx:]

    with open(BACKEND_PY, "w") as f:
        f.write(content)
    print(f"  Variant applied: {variant_name} - {variant_config['desc']}")
    return True


def _generate_preprocess_function(config):
    """Generate preprocess_image function body based on variant config."""
    lines = []
    lines.append("def preprocess_image(image: Image.Image) -> Image.Image:")
    lines.append("    image = image.convert(\"RGB\")")
    
    if config["upscale_2x"]:
        lines.append("    max_side = 2600")
        lines.append("    width, height = image.size")
        lines.append("    largest_side = max(width, height)")
        lines.append("    if largest_side > max_side:")
        lines.append("        scale = max_side / largest_side")
        lines.append("        image = image.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)")
    
    lines.append("    rgb = np.array(image)")
    
    if config["clahe"]:
        lines.append("    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)")
        lines.append("    l_channel, a_channel, b_channel = cv2.split(lab)")
        lines.append("    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))")
        lines.append("    enhanced_l = clahe.apply(l_channel)")
        lines.append("    enhanced = cv2.merge((enhanced_l, a_channel, b_channel))")
        lines.append("    rgb = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)")
    
    if config["denoise"]:
        lines.append("    rgb = cv2.fastNlMeansDenoisingColored(rgb, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21)")
    
    if config["skew_fix"]:
        lines.append("    angle = estimate_skew_angle(rgb)")
        lines.append("    if abs(angle) > 0.3:")
        lines.append("        rgb = rotate_image(rgb, angle)")
    
    lines.append("    return Image.fromarray(rgb).convert(\"RGB\")")
    return "\n".join(lines) + "\n\n"


def _generate_encode_function(config):
    """Generate image_file_to_ollama_base64 function body based on variant config."""
    fmt = config.get("image_format", "PNG")
    lines = []
    lines.append("def image_file_to_ollama_base64(image_path: Path) -> str:")
    lines.append("    with Image.open(image_path) as image:")
    lines.append("        image = image.convert(\"RGB\")")
    
    if config["upscale_2x"]:
        lines.append("        w, h = image.size")
        lines.append("        if max(w, h) < 4000:")
        lines.append("            image = image.resize((w * 2, h * 2), Image.Resampling.LANCZOS)")
    
    lines.append("        with BytesIO() as buffer:")
    lines.append(f"            image.save(buffer, format=\"{fmt}\")")
    lines.append("            return base64.b64encode(buffer.getvalue()).decode(\"ascii\")")
    
    return "\n".join(lines) + "\n\n"


# ============================================================
# HELPER: Run OCR and Capture Results
# ============================================================

import requests

def run_ocr(pdf_path: Path, timeout: int = 1800) -> dict:
    """
    Send PDF to OCR endpoint and capture full results.
    Returns a dict with all metrics.
    """
    start_time = time.perf_counter()
    
    with open(pdf_path, "rb") as f:
        files = {"file": (pdf_path.name, f, "application/pdf")}
        try:
            response = requests.post(OCR_URL, files=files, timeout=timeout)
        except requests.exceptions.Timeout:
            return {
                "status": "timeout",
                "error": f"Request timed out after {timeout}s",
                "total_time_seconds": timeout,
            }
        except requests.exceptions.ConnectionError as e:
            return {
                "status": "connection_error",
                "error": str(e),
                "total_time_seconds": 0,
            }
        except requests.exceptions.RequestException as e:
            return {
                "status": "request_error",
                "error": str(e),
                "total_time_seconds": time.perf_counter() - start_time,
            }
    
    elapsed = time.perf_counter() - start_time
    
    if response.status_code != 200:
        return {
            "status": "http_error",
            "error": f"HTTP {response.status_code}: {response.text[:500]}",
            "total_time_seconds": elapsed,
        }
    
    try:
        data = response.json()
    except json.JSONDecodeError as e:
        return {
            "status": "parse_error",
            "error": f"JSON decode error: {e}",
            "total_time_seconds": elapsed,
            "raw_text": response.text[:1000],
        }
    
    # Extract metrics
    pages = data.get("pages", [])
    metadata = data.get("metadata", {})
    
    # Per-page character counts
    per_page_chars = {}
    per_page_words = {}
    total_unclear = 0
    total_chars = 0
    total_words = 0
    low_content_pages = 0
    
    for page in pages:
        pn = page.get("page", 0)
        text = page.get("text", "") or ""
        chars = len(text)
        words = len(text.split())
        unclear = len(re.findall(r'\[unclear\]', text))
        
        per_page_chars[pn] = chars
        per_page_words[pn] = words
        total_unclear += unclear
        total_chars += chars
        total_words += words
        
        if chars < 100:
            low_content_pages += 1
    
    # Question detection
    full_text = data.get("text", "") or ""
    question_matches = re.findall(
        r"(?:^|\n)\s*(?:(?:Q|MCQ|VSA|SA|LA)\s*[.\-:]?\s*)?(\d+)[a-zA-Z]?\s*[).\-:]",
        full_text,
    )
    unique_questions = len(set(question_matches))
    
    # Structured answers
    structured = data.get("structured_answers", []) or []
    
    return {
        "status": "success",
        "total_time_seconds": round(elapsed, 2),
        "processing_time": metadata.get("processing_time", round(elapsed, 2)),
        "total_characters": total_chars,
        "total_words": total_words,
        "total_unclear": total_unclear,
        "low_content_pages": low_content_pages,
        "pages_total": len(pages),
        "questions_detected": unique_questions,
        "structured_answers_count": len(structured),
        "per_page_chars": per_page_chars,
        "per_page_words": per_page_words,
        "full_text_preview": full_text[:500],
        "error": None,
    }


# ============================================================
# MAIN BENCHMARK LOOP
# ============================================================

def run_benchmark(pdf_path: Path) -> list:
    """Run all model × variant combinations and return results."""
    all_results = []
    
    # Backup original files
    print("\n[STEP] Backing up original config files...")
    backup_files()
    
    try:
        for model in MODELS:
            for variant_name, variant_config in VARIANTS.items():
                print(f"\n{'='*60}")
                print(f"RUN: Model={model} | Variant={variant_name}")
                print(f"{'='*60}")
                
                # 1. Set model in .env
                print("[1/4] Setting model...")
                if not set_model(model):
                    print("  SKIPPING this combination.")
                    continue
                
                # 2. Apply variant to backend.py
                print("[2/4] Applying preprocessing variant...")
                if not apply_variant(variant_name, variant_config):
                    print("  SKIPPING this combination.")
                    continue
                
                # 3. Restart backend
                print("[3/4] Restarting backend...")
                proc = restart_backend()
                if proc is None:
                    print("  SKIPPING this combination.")
                    all_results.append({
                        "model": model,
                        "variant": variant_name,
                        "variant_desc": variant_config["desc"],
                        "status": "server_failure",
                        "error": "Backend failed to start",
                        "total_time_seconds": None,
                        "total_characters": None,
                        "total_words": None,
                        "total_unclear": None,
                        "low_content_pages": None,
                        "pages_total": None,
                        "questions_detected": None,
                        "structured_answers_count": None,
                        "per_page_chars": {},
                        "per_page_words": {},
                    })
                    continue
                
                # 4. Run OCR
                print(f"[4/4] Running OCR on: {pdf_path.name}...")
                print(f"  (this may take 5-25 minutes per run)")
                result = run_ocr(pdf_path)
                result["model"] = model
                result["variant"] = variant_name
                result["variant_desc"] = variant_config["desc"]
                
                if result["status"] == "success":
                    print(f"  OK: {result['total_characters']} chars, "
                          f"{result['total_words']} words, "
                          f"in {result['total_time_seconds']}s")
                else:
                    print(f"  FAILED: {result.get('error', 'Unknown error')}")
                
                all_results.append(result)
                
                # Save intermediate results after each run
                save_intermediate_results(all_results)
                
                # Stop backend after each run (will be restarted for next)
                stop_backend()
                time.sleep(2)
        
        print(f"\n{'='*60}")
        print("ALL RUNS COMPLETE!")
        print(f"{'='*60}")
        
    finally:
        # Restore original files
        print("\n[FINAL] Restoring original config files...")
        try:
            stop_backend()
        except:
            pass
        restore_files()
        print("  Config files restored.")
    
    return all_results


def save_intermediate_results(results):
    """Save results so far to JSON file."""
    with open(RESULTS_FILE, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "total_runs": len(results),
            "results": results,
        }, f, indent=2)
    print(f"  Intermediate results saved ({len(results)} runs)")


# ============================================================
# REPORT GENERATION
# ============================================================

def generate_html_report(results: list, pdf_name: str):
    """Generate an HTML report from benchmark results."""
    html = []
    html.append("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>OCR Model Benchmark Report</title>
<style>
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 1400px; margin: 0 auto; padding: 20px; background: #f5f5f5; }
    h1, h2, h3 { color: #1a1a2e; }
    table { border-collapse: collapse; width: 100%; margin: 20px 0; background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
    th, td { padding: 10px 12px; text-align: right; border-bottom: 1px solid #e0e0e0; font-size: 13px; }
    th { background: #1a1a2e; color: white; font-weight: 600; text-align: center; }
    td:first-child, th:first-child { text-align: left; }
    tr:hover { background: #f0f0ff; }
    .status-ok { color: #2e7d32; font-weight: bold; }
    .status-fail { color: #c62828; font-weight: bold; }
    .best { background: #e8f5e9 !important; }
    .worst { background: #ffebee !important; }
    .section { margin: 40px 0; }
    .summary { background: white; padding: 20px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
    .conf-bar { display: inline-block; height: 16px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }
    .meta { font-size: 12px; color: #666; }
</style>
</head>
<body>
<h1>OCR Model Benchmark Report</h1>
""")
    
    html.append(f'<div class="meta">')
    html.append(f'<p><strong>Document:</strong> {pdf_name}</p>')
    html.append(f'<p><strong>Date:</strong> {datetime.now().strftime("%Y-%m-%d %H:%M")}</p>')
    html.append(f'<p><strong>Total Runs:</strong> {len(results)} (3 models × 3 variants)</p>')
    html.append('</div>')
    
    # Summary metrics helper
    def get_val(r, key):
        v = r.get(key)
        if v is None:
            return "N/A"
        return v
    
    def fmt_num(v):
        if isinstance(v, (int, float)):
            return f"{v:>8}"
        return f"{str(v):>8}"
    
    # ============ OVERALL TABLE ============
    html.append('<div class="section">')
    html.append('<h2>1. Overall Performance Comparison</h2>')
    html.append('<table>')
    html.append('<tr>')
    html.append('<th>Model</th><th>Variant</th><th>Status</th>')
    html.append('<th>Time (s)</th><th>Chars</th><th>Words</th>')
    html.append('<th>[unclear]</th><th>LowCh Pages</th>')
    html.append('<th>Questions</th><th>Conf Score</th>')
    html.append('</tr>')
    
    # Calculate confidence scores for each run
    max_chars = max((r.get("total_characters", 0) or 0) for r in results)
    
    for r in results:
        status = r.get("status", "unknown")
        chars = r.get("total_characters", 0) or 0
        words = r.get("total_words", 0) or 0
        unclear = r.get("total_unclear", 0) or 0
        low_pages = r.get("low_content_pages", 0) or 0
        questions = r.get("questions_detected", 0) or 0
        time_s = r.get("total_time_seconds")
        
        # Confidence: composite score
        # - char completeness: chars/max_chars (30%)
        # - clarity: 1 - (unclear/max(chars,1)) (25%)
        # - page coverage: (1 - low_pages/pages_total) (25%)
        # - question detection: questions/39 (20%)
        pages = r.get("pages_total", 22) or 22
        char_score = min(chars / max(max_chars, 1), 1.0)
        clarity = 1.0 - min(unclear / max(chars, 1) * 100, 1.0)
        coverage = 1.0 - (low_pages / max(pages, 1))
        q_score = min(questions / 39.0, 1.0)
        conf = round((char_score * 0.30 + clarity * 0.25 + coverage * 0.25 + q_score * 0.20) * 100, 1)
        
        status_class = "status-ok" if status == "success" else "status-fail"
        time_str = f"{time_s:.0f}" if time_s else "-"
        
        html.append(f'<tr>')
        html.append(f'<td>{r["model"]}</td>')
        html.append(f'<td>{r["variant"]}</td>')
        html.append(f'<td class="{status_class}">{status}</td>')
        html.append(f'<td>{time_str}</td>')
        html.append(f'<td>{fmt_num(chars)}</td>')
        html.append(f'<td>{fmt_num(words)}</td>')
        html.append(f'<td>{fmt_num(unclear)}</td>')
        html.append(f'<td>{fmt_num(low_pages)}</td>')
        html.append(f'<td>{fmt_num(questions)}</td>')
        
        # Conf score bar
        bar_color = "#2e7d32" if conf >= 70 else "#f57c00" if conf >= 40 else "#c62828"
        html.append(f'<td><span class="conf-bar" style="width:{conf}px;background:{bar_color}"></span>{conf}%</td>')
        html.append('</tr>')
    
    html.append('</table>')
    html.append('</div>')
    
    # ============ PER-PAGE CHARACTER BREAKDOWN ============
    html.append('<div class="section">')
    html.append('<h2>2. Per-Page Character Breakdown (Best Variant per Model)</h2>')
    html.append('<table>')
    
    # Find best variant (highest chars) for each model
    best_per_model = {}
    for r in results:
        if r.get("status") != "success":
            continue
        m = r["model"]
        chars = r.get("total_characters", 0) or 0
        if m not in best_per_model or chars > best_per_model[m].get("total_characters", 0):
            best_per_model[m] = r
    
    # Header
    html.append('<tr><th>Page</th>')
    for m in MODELS:
        if m in best_per_model:
            html.append(f'<th>{m}<br><span class="meta">{best_per_model[m]["variant"]}</span></th>')
    html.append('</tr>')
    
    # Rows
    all_pages = set()
    for r in best_per_model.values():
        all_pages.update(r.get("per_page_chars", {}).keys())
    all_pages = sorted(all_pages)
    
    for p in all_pages:
        html.append(f'<tr><td style="text-align:center">{p}</td>')
        for m in MODELS:
            if m in best_per_model:
                chars = best_per_model[m].get("per_page_chars", {}).get(p, 0)
                cls = ""
                if chars < 100:
                    cls = ' class="worst"'
                elif chars > 500:
                    cls = ' class="best"'
                html.append(f'<td{cls}>{chars}</td>')
        html.append('</tr>')
    
    html.append('</table>')
    html.append('</div>')
    
    # ============ ERROR ANALYSIS ============
    html.append('<div class="section">')
    html.append('<h2>3. Error Analysis</h2>')
    html.append('<table>')
    html.append('<tr><th>Model</th><th>Variant</th><th>Status</th><th>Error / Notes</th></tr>')
    
    for r in results:
        status = r.get("status", "unknown")
        err = r.get("error") or ""
        if status != "success":
            html.append(f'<tr class="status-fail">')
            html.append(f'<td>{r["model"]}</td><td>{r["variant"]}</td>')
            html.append(f'<td>{status}</td><td style="text-align:left;font-size:12px">{err}</td>')
            html.append('</tr>')
    
    html.append('</table>')
    html.append('</div>')
    
    # ============ DETAILED RESULTS ============
    html.append('<div class="section">')
    html.append('<h2>4. Detailed Results Per Run</h2>')
    
    for r in results:
        html.append('<div class="summary" style="margin:10px 0">')
        html.append(f'<h3>{r["model"]} — {r["variant"]} ({r["variant_desc"]})</h3>')
        html.append(f'<p><strong>Status:</strong> {r.get("status")}</p>')
        if r.get("error"):
            html.append(f'<p><strong>Error:</strong> {r["error"]}</p>')
        if r.get("total_characters") is not None:
            html.append(f'<p><strong>Total:</strong> {r["total_characters"]} chars, '
                       f'{r["total_words"]} words, {r["total_time_seconds"]:.0f}s, '
                       f'{r["total_unclear"]} × [unclear]</p>')
        if r.get("full_text_preview"):
            html.append(f'<pre style="background:#f0f0f0;padding:10px;font-size:12px;max-height:200px;overflow:auto">'
                       f'{r["full_text_preview"]}</pre>')
        html.append('</div>')
    
    html.append('</div>')
    
    # ============ RECOMMENDATION ============
    html.append('<div class="section">')
    html.append('<h2>5. Recommendation</h2>')
    html.append('<div class="summary">')
    
    # Find best overall
    best_run = None
    best_score = -1
    for r in results:
        if r.get("status") != "success":
            continue
        chars = r.get("total_characters", 0) or 0
        unclear = r.get("total_unclear", 0) or 0
        score = chars - (unclear * 50)  # penalty for unclear
        if score > best_score:
            best_score = score
            best_run = r
    
    if best_run:
        html.append(f'<p><strong>Best combination:</strong> {best_run["model"]} + {best_run["variant"]}</p>')
        html.append(f'<p><strong>Chars extracted:</strong> {best_run["total_characters"]}</p>')
        html.append(f'<p><strong>Time:</strong> {best_run["total_time_seconds"]:.0f}s</p>')
    
    html.append('</div>')
    html.append('</div>')
    
    html.append('</body></html>')
    
    return "\n".join(html)


# ============================================================
# MAIN ENTRY POINT
# ============================================================

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 benchmark_models.py <path_to_pdf_file>")
        sys.exit(1)
    
    pdf_path = Path(sys.argv[1])
    if not pdf_path.exists():
        print(f"ERROR: File not found: {pdf_path}")
        sys.exit(1)
    
    print("=" * 60)
    print("  OCR MODEL BENCHMARK")
    print("=" * 60)
    print(f"\nPDF: {pdf_path.name}")
    print(f"Models: {', '.join(MODELS)}")
    print(f"Variants: {', '.join(VARIANTS.keys())}")
    print(f"Total runs: {len(MODELS) * len(VARIANTS)}")
    print(f"\nEstimated time: {len(MODELS) * len(VARIANTS) * 15}-{len(MODELS) * len(VARIANTS) * 25} minutes")
    print(f"\nFiles will be backed up and restored automatically.")
    
    # Check if psutil is available
    try:
        import psutil
    except ImportError:
        print("\nWARNING: psutil not installed. Install it with: pip install psutil")
        print("The script will fall back to pkill for server management.\n")
    
    input("\nPress Enter to start the benchmark or Ctrl+C to cancel...")
    
    # Run
    results = run_benchmark(pdf_path)
    
    # Generate report
    print("\n[FINAL] Generating HTML report...")
    html = generate_html_report(results, pdf_path.name)
    report_path = ROOT_DIR / "benchmark_report.html"
    with open(report_path, "w") as f:
        f.write(html)
    print(f"  Report saved to: {report_path}")
    
    # Also save final JSON
    save_intermediate_results(results)
    
    # Print summary to console
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for r in results:
        if r["status"] == "success":
            print(f"  {r['model']:40s} {r['variant']:15s} | "
                  f"{r['total_characters']:5d} chars | "
                  f"{r['total_time_seconds']:7.0f}s | "
                  f"{r['total_unclear']:2d} unclear")
        else:
            print(f"  {r['model']:40s} {r['variant']:15s} | FAILED: {r.get('error', '')[:50]}")
    
    print(f"\nOpen the report: open {report_path}")
    print("Done.")


if __name__ == "__main__":
    main()