import base64
import json
import os
from typing import Tuple, Any, Optional
import time
import requests
from PIL import Image
import gradio as gr
import gradio_client.utils as gradio_client_utils
import re
from starlette.templating import Jinja2Templates
from urllib.parse import urlparse, urlunparse


_original_json_schema_to_python_type = gradio_client_utils.json_schema_to_python_type


def _safe_json_schema_to_python_type(schema):
    try:
        return _original_json_schema_to_python_type(schema)
    except TypeError as exc:
        if "not iterable" in str(exc):
            return "Any"
        raise


gradio_client_utils.json_schema_to_python_type = _safe_json_schema_to_python_type

_original_template_response = Jinja2Templates.TemplateResponse


def _compatible_template_response(self, *args, **kwargs):
    if len(args) >= 2 and isinstance(args[0], str) and isinstance(args[1], dict):
        template_name = args[0]
        context = args[1]
        request = context.get("request")
        if request is not None:
            return _original_template_response(
                self,
                request,
                template_name,
                context,
                *args[2:],
                **kwargs,
            )

    return _original_template_response(self, *args, **kwargs)


Jinja2Templates.TemplateResponse = _compatible_template_response

# =========================
# Config
# =========================
DEFAULT_API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000/ocr")
TOKEN = os.environ.get("TOKEN")
DEFAULT_STUDENT_ID_LABELS = "student,student id,roll no,roll number,registration no,registration number,reg no"
DEFAULT_ASSIGNMENT_ID_LABELS = "assignment,assignment id,assignment code,exam id,test id"
GOOGLE_FONTS_URL = "<link href='https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@400;700&display=swap' rel='stylesheet'>"
LATEX_DELIMS = [
    {"left": "$$", "right": "$$", "display": True},
    {"left": "$",  "right": "$",  "display": False},
    {"left": "\\(", "right": "\\)", "display": False},
    {"left": "\\[", "right": "\\]", "display": True},
]
AUTH_HEADER = {"Authorization": f"bearer {TOKEN}"} if TOKEN else {}

# =========================
# Base64 helpers
# =========================

def image_to_base64_data_url(filepath: str) -> str:
    """仅用于本地上传预览的兼容方案；URL 预览不会用到它。"""
    try:
        ext = os.path.splitext(filepath)[1].lower()
        mime_types = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp"}
        mime_type = mime_types.get(ext, "image/jpeg")
        with open(filepath, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded_string}"
    except Exception as e:
        print(f"Error encoding image to Base64: {e}")
        return ""

def file_to_base64_data_url(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()
    mime_types = {
        ".pdf": "application/pdf",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }
    mime_type = mime_types.get(ext, "application/octet-stream")
    try:
        with open(filepath, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"
    except Exception as e:
        print(f"Error encoding file to Base64: {e}")
        return ""

def _escape_inequalities_in_math(md: str) -> str:
    """把数学块中的 < > 替换为 \\lt \\gt，避免被 Markdown 误解析。"""
    _MATH_PATTERNS = [
        re.compile(r"\$\$([\s\S]+?)\$\$"),
        re.compile(r"\$([^\$]+?)\$"),
        re.compile(r"\\\[([\s\S]+?)\\\]"),
        re.compile(r"\\\(([\s\S]+?)\\\)"),
    ]

    def fix(s: str) -> str:
        s = s.replace("<=", r" \le ").replace(">=", r" \ge ")
        s = s.replace("≤", r" \le ").replace("≥", r" \ge ")
        s = s.replace("<", r" \lt ").replace(">", r" \gt ")
        return s

    for pat in _MATH_PATTERNS:
        md = pat.sub(lambda m: m.group(0).replace(m.group(1), fix(m.group(1))), md)
    return md

# =========================
# UI Helpers（URL直链渲染）
# =========================
def render_uploaded_image_div(path_or_url: str) -> str:
    """
    支持两种输入：
    - 远程 URL：直接用 <img src="URL"> 渲染
    - 本地文件：为兼容旧逻辑，依然转 data: URL 预览（也可以改为 File 组件，这里先保持一致）
    """
    if not path_or_url:
        return ""
    is_url = isinstance(path_or_url, str) and path_or_url.startswith(("http://", "https://"))
    if is_url:
        src = path_or_url  # 直接远程URL
    elif os.path.splitext(path_or_url)[1].lower() == ".pdf":
        src = file_to_base64_data_url(path_or_url)
        return f"""
        <div class="uploaded-image">
            <iframe src="{src}" title="PDF preview" style="width:100%;height:100%;border:0;"></iframe>
        </div>
        """
    else:
        src = image_to_base64_data_url(path_or_url)  # 本地上传时的兼容
    return f"""
    <div class="uploaded-image">
        <img src="{src}" alt="Preview image" style="width:100%;height:100%;object-fit:contain;" loading="lazy"/>
    </div>
    """

def update_preview_visibility(path_or_url):
    if path_or_url:
        html_content = render_uploaded_image_div(path_or_url)
        return gr.update(value=html_content, visible=True)
    else:
        return gr.update(value="", visible=False)

# =========================
# API 调用逻辑（支持URL或本地文件）
# =========================
def _read_upload_content(path_or_url: str) -> Tuple[bytes, str]:
    """
    输入可以是本地文件路径或远程URL。
    - URL：仅在发请求给后端时下载字节转Base64（不影响前端渲染）。
    - 本地：读取文件字节。
    """
    if not path_or_url:
        raise ValueError("Please upload an image first.")

    is_url = isinstance(path_or_url, str) and path_or_url.startswith(("http://", "https://"))
    content: bytes
    if is_url:
        r = requests.get(path_or_url, timeout=600)
        r.raise_for_status()
        content = r.content
        ext = os.path.splitext(urlparse(path_or_url).path)[1].lower()
    else:
        ext = os.path.splitext(path_or_url)[1].lower()
        with open(path_or_url, "rb") as f:
            content = f.read()

    return content, ext

def _normalize_backend_ocr_url(api_url: str) -> str:
    parsed = urlparse((api_url or DEFAULT_API_URL).strip())
    path = parsed.path.rstrip("/")

    if path in {"", "/"}:
        path = "/ocr"
    elif not path.endswith("/ocr"):
        path = f"{path}/ocr"

    return urlunparse(parsed._replace(path=path, params="", query="", fragment=""))

def _call_api(api_url: str, path_or_url: str, use_layout_detection: bool,
              prompt_label: Optional[str], use_chart_recognition: bool = False,
              use_doc_unwarping: bool = True, use_doc_orientation_classify: bool = True,
              student_id_labels: str = "", assignment_id_labels: str = "") -> dict[str, Any]:
    content, ext = _read_upload_content(path_or_url)
    backend_url = _normalize_backend_ocr_url(api_url)
    filename = "upload.pdf" if ext == ".pdf" or content.startswith(b"%PDF") else f"upload{ext or '.png'}"

    try:
        print(f"Sending OCR request to {backend_url}...")
        start_time = time.time()
        resp = requests.post(
            backend_url,
            files={"file": (filename, content)},
            data={
                "student_id_labels": student_id_labels,
                "assignment_id_labels": assignment_id_labels,
            },
            headers=AUTH_HEADER,
            timeout=1200,
        )
        end_time = time.time()
        print(f"Received OCR response in {end_time - start_time:.2f} seconds.")
        resp.raise_for_status()
        backend_data = resp.json()
    except requests.exceptions.RequestException as e:
        body = getattr(getattr(e, "response", None), "text", "")
        detail = f"\n\nBackend response:\n{body}" if body else ""
        raise gr.Error(f"Backend OCR request failed: {e}{detail}")
    except json.JSONDecodeError:
        raise gr.Error(f"Invalid JSON response from backend:\n{getattr(resp, 'text', '')}")

    response_text = (
        backend_data.get("markdown")
        or backend_data.get("text")
        or backend_data.get("raw_text")
        or ""
    )
    output_images = {}
    visualization_image = backend_data.get("visualization_image")
    if visualization_image:
        output_images["visualization"] = f"data:image/png;base64,{visualization_image}"

    return {
        "result": {
            "layoutParsingResults": [
                {
                    "markdown": {
                        "text": response_text,
                        "images": {},
                    },
                    "outputImages": output_images,
                }
            ]
        },
        "raw": backend_data,
    }

def _process_api_response_page(result: dict[str, Any]) -> Tuple[str, str, str]:
    """
    处理后端返回结果：
    1) 把 markdown 里的占位图路径替换为真实URL
    2) 构造一个可视化<img>（如果有）
    """
    layout_results = (result or {}).get("layoutParsingResults", [])
    if not layout_results:
        return "No content was recognized.", "<p>No visualization available.</p>", ""

    page0 = layout_results[0] or {}
    md_data = page0.get("markdown") or {}
    md_text = md_data.get("text", "") or ""
    md_images_map = md_data.get("images", {})

    if md_images_map:
        for placeholder_path, image_url in md_images_map.items():
            md_text = md_text.replace(f'src="{placeholder_path}"', f'src="{image_url}"') \
                             .replace(f']({placeholder_path})', f']({image_url})')

    output_html = "<p style='text-align:center; color:#888;'>No visualization image available.</p>"
    out_imgs = page0.get("outputImages") or {}
    sorted_urls = [img_url for _, img_url in sorted(out_imgs.items()) if img_url]

    output_image_url: Optional[str] = None
    if len(sorted_urls) >= 2:
        output_image_url = sorted_urls[1]
    elif sorted_urls:
        output_image_url = sorted_urls[0]

    if output_image_url:
        print(f"Found visualization image URL: {output_image_url}")
        output_html = f'<img src="{output_image_url}" alt="Detection Visualization" loading="lazy">'

    md_text = _escape_inequalities_in_math(md_text)
    return md_text or "(Empty result)", output_html, md_text

def _assignment_json_raw(data: dict[str, Any]) -> str:
    raw = data.get("raw", {}) if isinstance(data, dict) else {}
    assignment = raw.get("json_output") or raw.get("assignment")
    if assignment:
        return json.dumps(assignment, ensure_ascii=False, indent=2)
    return ""

def handle_complex_doc(
    path_or_url: str,
    use_chart_recognition: bool,
    use_doc_unwarping: bool,
    use_doc_orientation_classify: bool,
    student_id_labels: str,
    assignment_id_labels: str,
) -> Tuple[str, str, str]:
    if not path_or_url:
        raise gr.Error("Please upload an image first.")
    data = _call_api(DEFAULT_API_URL, path_or_url, use_layout_detection=True,
                     prompt_label=None, use_chart_recognition=use_chart_recognition,
                     use_doc_unwarping=use_doc_unwarping,
                     use_doc_orientation_classify=use_doc_orientation_classify,
                     student_id_labels=student_id_labels,
                     assignment_id_labels=assignment_id_labels)
    result = data.get("result", {})
    md_preview, output_html, md_raw = _process_api_response_page(result)
    return md_preview, output_html, _assignment_json_raw(data) or md_raw

def handle_targeted_recognition(path_or_url: str, prompt_choice: str) -> Tuple[str, str]:
    if not path_or_url:
        raise gr.Error("Please upload an image first.")
    mapping = {
        "Text Recognition": "ocr",
        "Formula Recognition": "formula",
        "Table Recognition": "table",
        "Chart Recognition": "chart",
    }
    label = mapping.get(prompt_choice, "ocr")
    data = _call_api(DEFAULT_API_URL, path_or_url, use_layout_detection=False, prompt_label=label, use_doc_unwarping=False, use_doc_orientation_classify=False)
    result = data.get("result", {})
    md_preview, _, md_raw = _process_api_response_page(result)
    return md_preview, _assignment_json_raw(data) or md_raw

# =========================
# CSS & UI
# =========================
custom_css = """
body, .gradio-container { font-family: "Noto Sans SC", "Microsoft YaHei", "PingFang SC", sans-serif; }
.gradio-container { padding: 4px 0 !important; }
footer { display: none !important; }
.gradio-container [data-testid="tabs"], .gradio-container .tabs { margin-top: 0 !important; }
.gradio-container [data-testid="tabitem"], .gradio-container .tabitem { padding-top: 4px !important; }
.prompt-grid { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }
.prompt-grid button { height: 40px !important; padding: 0 12px !important; border-radius: 8px !important; font-weight: 600 !important; font-size: 13px !important; letter-spacing: 0.2px; }
#image_preview_vl, #image_preview_doc { height: 400px !important; overflow: auto; }
#image_preview_vl img, #image_preview_doc img, #vis_image_doc img { width: 100% !important; height: auto !important; object-fit: contain !important; display: block; }
#md_preview_vl, #md_preview_doc { max-height: 540px; min-height: 180px; overflow: auto; scrollbar-gutter: stable both-edges; }
#md_preview_vl .prose, #md_preview_doc .prose { line-height: 1.7 !important; }
#md_preview_vl .prose img, #md_preview_doc .prose img { display: block; margin: 0 auto; max-width: 100%; height: auto; }
.checkbox-row .gradio-checkbox { flex-grow: 1; text-align: center; }
"""

with gr.Blocks(head=GOOGLE_FONTS_URL, css=custom_css, theme=gr.themes.Soft()) as demo:
    with gr.Tabs():
        # ===================== Document Parsing =====================
        with gr.Tab("Document Parsing"):
            with gr.Row():
                with gr.Column(scale=5):
                    file_doc = gr.File(label="Upload Image or PDF", file_count="single", type="filepath", file_types=["image", ".pdf"])
                    preview_doc_html = gr.HTML(value="", elem_id="image_preview_doc", visible=False)
                    gr.Markdown("_(Use this mode for recognizing full-page documents such as reports, papers, or magazines. **Note: Headers, footers, and page numbers are ignored by default. For full results including these elements, you can obtain the raw JSON via locally deployed PaddleOCR inference.**)_")
                    gr.Markdown("💡 *To recognize a single, pre-cropped element (e.g., a table or formula), switch to the 'Element-level Recognition' tab for better results.*")

                    with gr.Row(variant="panel"):
                        with gr.Column(scale=2):
                            btn_parse = gr.Button("Parse Document", variant="primary")
                        with gr.Column(scale=3):
                            with gr.Row(elem_classes=["checkbox-row"]):
                                chart_parsing_switch = gr.Checkbox(label="Enable chart parsing", value=False, min_width=10)
                                doc_unwarping_switch = gr.Checkbox(label="Enable document unwarping", value=False, min_width=10)
                                doc_orientation_switch = gr.Checkbox(label="Enable orientation classification", value=False, min_width=10)

                with gr.Column(scale=7):
                    with gr.Tabs():
                        with gr.Tab("Markdown Preview"):
                            md_preview_doc = gr.Markdown("Please upload an image and click 'Parse Document'.", latex_delimiters=LATEX_DELIMS, elem_id="md_preview_doc")
                        with gr.Tab("Visualization"):
                            vis_image_doc = gr.HTML(label="Detection Visualization", elem_id="vis_image_doc")
                        with gr.Tab("Markdown Source"):
                            md_raw_doc = gr.Code(label="Markdown Source Code", language="markdown")

            def on_file_doc_change(fp):
                return update_preview_visibility(fp)

            file_doc.change(fn=on_file_doc_change, inputs=[file_doc], outputs=[preview_doc_html])

            student_id_labels_state = gr.State(DEFAULT_STUDENT_ID_LABELS)
            assignment_id_labels_state = gr.State(DEFAULT_ASSIGNMENT_ID_LABELS)

            def parse_doc_router(
                fp,
                use_chart,
                use_unwarping,
                use_orientation,
                student_id_labels,
                assignment_id_labels,
            ):
                if not fp:
                    raise gr.Error("Please upload an image or PDF first.")
                return handle_complex_doc(
                    fp,
                    use_chart,
                    use_unwarping,
                    use_orientation,
                    student_id_labels,
                    assignment_id_labels,
                )

            btn_parse.click(
                fn=parse_doc_router,
                inputs=[
                    file_doc,
                    chart_parsing_switch,
                    doc_unwarping_switch,
                    doc_orientation_switch,
                    student_id_labels_state,
                    assignment_id_labels_state,
                ],
                outputs=[md_preview_doc, vis_image_doc, md_raw_doc],
            )

        # ===================== Element-level Recognition =====================
        with gr.Tab("Element-level Recognition"):
            with gr.Row():
                with gr.Column(scale=5):
                    file_vl = gr.File(label="Upload Image or PDF", file_count="single", type="filepath", file_types=["image", ".pdf"])
                    preview_vl_html = gr.HTML(value="", elem_id="image_preview_vl", visible=False)
                    gr.Markdown("_(Best for images with a **simple, single-column layout** (e.g., pure text), or for a **pre-cropped single element** like a table, formula, or chart.)_")
                    gr.Markdown("Choose a recognition type:")

                    with gr.Row(elem_classes=["prompt-grid"]):
                        btn_ocr = gr.Button("Text Recognition", variant="secondary")
                        btn_formula = gr.Button("Formula Recognition", variant="secondary")
                    with gr.Row(elem_classes=["prompt-grid"]):
                        btn_table = gr.Button("Table Recognition", variant="secondary")
                        btn_chart = gr.Button("Chart Recognition", variant="secondary")

                with gr.Column(scale=7):
                    with gr.Tabs():
                        with gr.Tab("Recognition Result"):
                            md_preview_vl = gr.Markdown("Please upload an image and click a recognition type.", latex_delimiters=LATEX_DELIMS, elem_id="md_preview_vl")
                        with gr.Tab("Raw Output"):
                            md_raw_vl = gr.Code(label="Raw Output", language="markdown")

            def on_file_vl_change(fp):
                return update_preview_visibility(fp)

            file_vl.change(fn=on_file_vl_change, inputs=[file_vl], outputs=[preview_vl_html])

            def parse_vl_router(fp, prompt_choice):
                if not fp:
                    raise gr.Error("Please upload an image or PDF first.")
                return handle_targeted_recognition(fp, prompt_choice)

            btn_ocr.click(fn=parse_vl_router, inputs=[file_vl, gr.State("Text Recognition")], outputs=[md_preview_vl, md_raw_vl])
            btn_formula.click(fn=parse_vl_router, inputs=[file_vl, gr.State("Formula Recognition")], outputs=[md_preview_vl, md_raw_vl])
            btn_table.click(fn=parse_vl_router, inputs=[file_vl, gr.State("Table Recognition")], outputs=[md_preview_vl, md_raw_vl])
            btn_chart.click(fn=parse_vl_router, inputs=[file_vl, gr.State("Chart Recognition")], outputs=[md_preview_vl, md_raw_vl])

if __name__ == "__main__":
    demo.queue(max_size=64).launch(
        share=False,
        server_name="127.0.0.1",
    )
