const DEFAULT_STUDENT_ID_LABELS =
  "student,student id,roll no,roll number,registration no,registration number,reg no";
const DEFAULT_ASSIGNMENT_ID_LABELS =
  "assignment,assignment id,assignment code,exam id,test id";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export async function runOcr(file, signal) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("student_id_labels", DEFAULT_STUDENT_ID_LABELS);
  formData.append("assignment_id_labels", DEFAULT_ASSIGNMENT_ID_LABELS);

  const response = await fetch(`${API_BASE_URL.replace(/\/$/, "")}/ocr`, {
    method: "POST",
    body: formData,
    signal,
  });

  if (!response.ok) {
    let detail = `OCR request failed with status ${response.status}`;
    try {
      const errorBody = await response.json();
      detail = errorBody.detail || detail;
    } catch {
      const text = await response.text();
      detail = text || detail;
    }
    throw new Error(detail);
  }

  return response.json();
}
