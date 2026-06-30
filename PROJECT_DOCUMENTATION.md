# PaddleOCR-VL Image and PDF OCR Service

## Overview

This project adds a lightweight OCR API and demo upload flow on top of the PaddleOCR repository. The custom service is implemented in `backend.py` and uses the Hugging Face Transformers interface for `PaddlePaddle/PaddleOCR-VL`.

The application accepts:

- Image files such as PNG, JPG, JPEG, BMP, TIFF, and other formats readable by Pillow.
- PDF files, which are rendered page by page into RGB images before OCR.

The backend exposes a single FastAPI endpoint, `/ocr`, that receives an uploaded file and returns extracted text. Image uploads return one text result. PDF uploads return combined text and a per-page result list.

## Main Files

| File | Purpose |
| --- | --- |
| `backend.py` | FastAPI backend for image and PDF OCR using PaddleOCR-VL. |
| `requirements.txt` | Python dependency list, including OCR, image, and PDF rendering packages. |
| `paddleocr-js/apps/demo/index.html` | Browser demo upload UI. The file input accepts both images and PDFs. |
| `paddleocr-js/apps/demo/src/main.ts` | Browser demo logic. Images use browser-side PaddleOCR.js; PDFs are sent to the backend `/ocr` API. |
| `README.md` | Upstream PaddleOCR project README. It is not specific to this custom backend. |

Note: `nano_backend.py` and `local_backend.py` are visible in the IDE tab list, but they are not present in the repository root at the time this documentation was generated.

## Backend Architecture

The backend is a FastAPI app:

```python
app = FastAPI()
```

It loads the model and processor at application startup:

```python
processor = AutoProcessor.from_pretrained(
    "PaddlePaddle/PaddleOCR-VL",
    trust_remote_code=True
)

model = AutoModel.from_pretrained(
    "PaddlePaddle/PaddleOCR-VL",
    trust_remote_code=True,
    dtype="auto"
)
```

The model ID used by the code is:

```python
MODEL_ID = "PaddlePaddle/PaddleOCR-VL"
```

The model is moved to the best available local device:

```python
device = "mps" if torch.backends.mps.is_available() else "cpu"
model.to(device)
```

On Apple Silicon machines, `mps` is used when available. Otherwise, the service falls back to CPU.

## API Endpoint

### `POST /ocr`

Receives a file upload through multipart form data.

Request field:

| Field | Type | Description |
| --- | --- | --- |
| `file` | `UploadFile` | Image or PDF file to process. |

Example using `curl`:

```bash
curl -X POST "http://localhost:8000/ocr" \
  -F "file=@sample.png"
```

PDF example:

```bash
curl -X POST "http://localhost:8000/ocr" \
  -F "file=@document.pdf"
```

## Image Upload Flow

For image files, the backend does the following:

1. Reads the uploaded file bytes.
2. Detects that the file is not a PDF.
3. Opens the file using Pillow:

   ```python
   Image.open(BytesIO(file_bytes))
   ```

4. Converts the image to RGB:

   ```python
   .convert("RGB")
   ```

5. Sends the image to the shared OCR function.
6. Returns a JSON object containing the recognized text.

Image response format:

```json
{
  "text": "recognized text from the image"
}
```

## PDF Upload Flow

PDF support is implemented by converting each PDF page into an image before OCR.

The backend identifies PDFs using three checks:

```python
is_pdf = (
    filename.endswith(".pdf")
    or content_type in {"application/pdf", "application/x-pdf"}
    or file_bytes.lstrip().startswith(b"%PDF")
)
```

This allows PDF detection even when the browser or client sends a generic MIME type.

If the file is a PDF:

1. The uploaded bytes are passed to `render_pdf_pages`.
2. PyMuPDF is imported as `fitz`.
3. The PDF is opened from memory:

   ```python
   fitz.open(stream=pdf_bytes, filetype="pdf")
   ```

4. Each page is rendered into a pixmap.
5. The default render scale is `fitz.Matrix(2, 2)`, which gives a higher-resolution raster image.
6. If the rendered page becomes larger than 2000 pixels in width or height, the code re-renders the page at `fitz.Matrix(1, 1)` to reduce memory and processing cost.
7. The pixmap bytes are converted to a Pillow RGB image:

   ```python
   Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
   ```

8. OCR is run once per rendered page.
9. The backend returns combined text and per-page text.

PDF response format:

```json
{
  "text": "page 1 text\n\npage 2 text",
  "pages": [
    {
      "page": 1,
      "text": "page 1 text"
    },
    {
      "page": 2,
      "text": "page 2 text"
    }
  ]
}
```

## OCR Execution

The OCR logic is centralized in `run_ocr`.

```python
def run_ocr(image: Image.Image) -> str:
```

This function receives one Pillow image and performs the following steps:

1. Calls the PaddleOCR-VL processor:

   ```python
   inputs = processor(
       images=image,
       return_tensors="pt"
   )
   ```

2. Moves all input tensors to the selected device:

   ```python
   inputs = {
       k: v.to(device)
       for k, v in inputs.items()
   }
   ```

3. Runs model generation without gradient tracking:

   ```python
   with torch.no_grad():
       output = model.generate(
           **inputs,
           max_new_tokens=1024
       )
   ```

4. Decodes model output into readable text:

   ```python
   processor.batch_decode(
       output,
       skip_special_tokens=True
   )[0]
   ```

The `max_new_tokens=1024` setting limits how much text the model can generate for one image or PDF page.

## Image Preprocessing Details

The explicit preprocessing in this project is intentionally small because the model-specific preprocessing is delegated to the Hugging Face `AutoProcessor`.

Explicit preprocessing:

- File bytes are loaded into Pillow.
- Images are converted to RGB.
- PDF pages are rasterized into RGB images.
- Images are passed to the model processor.

Processor-managed preprocessing likely includes:

- Resizing or scaling to the model's expected visual input format.
- Pixel conversion to numerical tensors.
- Normalization.
- Tensor shape formatting.
- Batch dimension creation.
- Conversion to PyTorch tensors because `return_tensors="pt"` is used.

The code does not manually perform:

- Grayscale conversion.
- Thresholding.
- Binarization.
- Deskewing.
- Denoising.
- Cropping.
- Morphological operations.
- Manual contrast enhancement.

## Error Handling

The backend raises FastAPI `HTTPException` responses for invalid or unsupported situations.

### Missing PDF Dependency

If PyMuPDF is not installed and a PDF is uploaded:

```json
{
  "detail": "PDF upload requires PyMuPDF. Install it with: pip install PyMuPDF"
}
```

HTTP status code: `500`

### Invalid PDF

If a PDF cannot be opened or rendered:

```json
{
  "detail": "Unable to read PDF file"
}
```

HTTP status code: `400`

### Empty PDF

If a PDF has no pages:

```json
{
  "detail": "PDF has no pages"
}
```

HTTP status code: `400`

### Invalid Image

If a non-PDF upload cannot be opened by Pillow:

```json
{
  "detail": "Unable to read image file"
}
```

HTTP status code: `400`

## Frontend Demo Behavior

The browser demo has been adjusted so the same file picker can choose images or PDFs.

The file input in `paddleocr-js/apps/demo/index.html` is:

```html
<input id="imageInput" type="file" accept="image/*,application/pdf,.pdf" hidden />
```

The button text is:

```html
Choose file
```

### Image Files in the Demo

For images, the demo keeps the original browser-side OCR path:

1. The selected image is converted to an `ImageBitmap`.
2. A preview is shown in the page.
3. OCR runs through `@paddleocr/paddleocr-js`.
4. The visualizer renders a side-by-side OCR visualization.
5. Detection and recognition metrics are shown.

The browser OCR engine uses runtime options from:

```typescript
const ORT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";
```

The default OCR tuning parameters are:

```typescript
textDetThresh: 0.3
textDetBoxThresh: 0.6
textDetUnclipRatio: 1.5
textRecScoreThresh: 0.1
```

### PDF Files in the Demo

For PDFs, the demo does not try to create an image preview in the browser. Instead:

1. The selected file is detected as a PDF by MIME type or `.pdf` extension.
2. The preview image is hidden.
3. The UI displays `PDF selected: <filename>`.
4. When the user clicks `Run OCR`, the PDF is posted to `/ocr` with `FormData`.
5. The backend performs PDF rendering and OCR.
6. The returned text is displayed in the results list.
7. The metrics panel shows the filename and number of processed pages.

This split is important because `createImageBitmap(file)` works for images but not for raw PDF documents.

## Dependencies

The custom backend relies on the following major dependencies:

| Dependency | Used For |
| --- | --- |
| `fastapi` | HTTP API framework. |
| `python-multipart` | Required by FastAPI for multipart file uploads. Install if not already present. |
| `Pillow` | Opening, converting, and representing images. |
| `PyMuPDF` | Rendering PDF pages into images through `fitz`. |
| `torch` | Model inference runtime and tensor device management. |
| `transformers` | Loading `AutoProcessor` and `AutoModel` for PaddleOCR-VL. |
| `opencv-python`, `opencv-contrib-python` | Present in requirements for PaddleOCR image processing ecosystem. |
| `numpy` | Numerical operations used throughout PaddleOCR dependencies. |
| `albumentations`, `albucore` | Image augmentation dependencies used by PaddleOCR components. |

The current `requirements.txt` includes many PaddleOCR ecosystem dependencies, but does not explicitly list all imports used by `backend.py`. If setting up from scratch, ensure these are also installed:

```bash
pip install fastapi uvicorn python-multipart torch transformers
```

Then install the project requirements:

```bash
pip install -r requirements.txt
```

## Running the Backend

Start the FastAPI service with Uvicorn:

```bash
uvicorn backend:app --host 0.0.0.0 --port 8000
```

The model is loaded at import time, so startup may take time and may download model files on the first run.

Expected startup messages:

```text
Loading PaddleOCR-VL...
MODEL READY ON mps
```

or:

```text
MODEL READY ON cpu
```

## Testing the API

### Test With an Image

```bash
curl -X POST "http://localhost:8000/ocr" \
  -F "file=@sample.jpg"
```

Expected response:

```json
{
  "text": "recognized text"
}
```

### Test With a PDF

```bash
curl -X POST "http://localhost:8000/ocr" \
  -F "file=@document.pdf"
```

Expected response:

```json
{
  "text": "combined recognized text",
  "pages": [
    {
      "page": 1,
      "text": "recognized text from page 1"
    }
  ]
}
```

## Running the Browser Demo

From the PaddleOCR.js workspace:

```bash
cd paddleocr-js
npm install
npm run dev:demo
```

The browser demo can select images and PDFs. Images are processed in the browser. PDFs are posted to the backend API, so the FastAPI service must also be running for PDF OCR.

If the frontend and backend run on different origins or ports, configure the frontend dev server proxy or update the PDF fetch URL in `paddleocr-js/apps/demo/src/main.ts`.

Current PDF request:

```typescript
fetch("/ocr", {
  method: "POST",
  body: formData
})
```

This assumes the frontend is served from the same origin as the backend, or that the dev server proxies `/ocr` to the backend.

## Output Design

The backend preserves the original image response shape to avoid breaking existing clients:

```json
{
  "text": "..."
}
```

PDF uploads add a `pages` field:

```json
{
  "text": "...",
  "pages": [...]
}
```

This allows simple clients to read only `text`, while more advanced clients can inspect page-level output.

## Performance Notes

- The model is loaded once at server startup and reused for all requests.
- `torch.no_grad()` disables gradient computation for faster inference and lower memory usage.
- PDF pages are processed sequentially.
- Large PDF pages are rendered at a lower scale when the 2x render exceeds 2000 pixels in width or height.
- Multi-page PDFs can be slow because OCR generation runs once per page.
- The selected device is either Apple `mps` or CPU. CUDA is not selected by the current code.

## Limitations

- There is no page limit for PDFs, so very large PDFs may take a long time.
- There is no file size limit in the custom endpoint.
- There is no authentication or rate limiting.
- PDF text extraction is not direct; every page is rasterized and then OCR is performed.
- The backend does not currently return bounding boxes, confidence scores, or layout structure.
- The image endpoint returns plain text only.
- The PDF endpoint returns page-level plain text only.
- The code loads the model during module import, so tests or scripts importing `backend.py` will also trigger model loading.
- The current backend does not select CUDA even if CUDA is available.

## Recommended Future Improvements

- Add request file size limits.
- Add a maximum PDF page count or optional `page_start` and `page_end` parameters.
- Add CUDA selection:

  ```python
  device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
  ```

- Add structured output if the selected model processor supports it.
- Add async/background job processing for large PDFs.
- Add CORS configuration if frontend and backend are served from different origins.
- Add automated tests with mocked model and processor objects.
- Add a health endpoint such as `/health`.
- Add model loading configuration through environment variables.

## Verification Performed

The backend syntax was checked with:

```bash
python -m py_compile backend.py
```

The TypeScript demo typecheck could not be completed in the current environment because `tsc` was not installed locally.

## Summary

This project provides a practical OCR service with a single upload endpoint. Images are processed directly after RGB conversion. PDFs are first converted into page images using PyMuPDF, then each page is processed through the same OCR model path. The frontend demo now supports selecting both images and PDFs, using browser-side OCR for images and backend OCR for PDFs.
