const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

async function postJson(path, payload) {
  const response = await fetch(`${API_BASE_URL.replace(/\/$/, "")}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const errorBody = await response.json();
      const raw = errorBody.detail;
      if (typeof raw === "string") detail = raw;
      else if (Array.isArray(raw)) {
        detail = raw
          .map((item) => item?.msg || item?.message || item?.detail || JSON.stringify(item))
          .join(", ");
      } else if (raw != null) {
        detail = raw.msg || raw.message || raw.detail || JSON.stringify(raw);
      }
    } catch {
      const text = await response.text();
      detail = text || detail;
    }
    throw new Error(detail);
  }

  return response.json();
}

export function createAssignment(payload) {
  return postJson("/assignment/create", payload);
}

export function uploadAnswerKey(payload) {
  return postJson("/answer-key/upload", payload);
}

export function mapEvaluation(payload) {
  return postJson("/evaluation/map", payload);
}

export async function getEvaluation(studentId, assignmentId) {
  const response = await fetch(
    `${API_BASE_URL.replace(/\/$/, "")}/evaluation/${encodeURIComponent(studentId)}/${encodeURIComponent(assignmentId)}`,
  );
  if (!response.ok) {
    let detail = `Mapping request failed with status ${response.status}`;
    try {
      const errorBody = await response.json();
      const raw = errorBody.detail;
      if (typeof raw === "string") detail = raw;
      else if (raw != null) detail = JSON.stringify(raw);
    } catch {
      const text = await response.text();
      detail = text || detail;
    }
    throw new Error(detail);
  }
  return response.json();
}
