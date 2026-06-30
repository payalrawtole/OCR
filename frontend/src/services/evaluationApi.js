const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

async function postJson(path, payload, signal) {
  const response = await fetch(`${API_BASE_URL.replace(/\/$/, "")}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const errorBody = await response.json();
      const raw = errorBody.detail;
      if (typeof raw === "string") detail = raw;
      else if (raw != null) detail = JSON.stringify(raw);
      else detail = detail;
    } catch {
      const text = await response.text();
      detail = text || detail;
    }
    throw new Error(detail);
  }

  return response.json();
}

export function uploadAssignment(payload, signal) {
  return postJson("/assignment/upload", payload, signal);
}

export function runEvaluation(payload, signal) {
  return postJson("/evaluation/run", payload, signal);
}

export async function getEvaluationResult(studentId, assignmentId) {
  const response = await fetch(
    `${API_BASE_URL.replace(/\/$/, "")}/evaluation/result/${encodeURIComponent(studentId)}/${encodeURIComponent(assignmentId)}`
  );
  if (!response.ok) {
    throw new Error(`Evaluation lookup failed with status ${response.status}`);
  }
  return response.json();
}