from __future__ import annotations

from typing import Any

import requests

DEFAULT_LLM_URL = "http://103.204.53.106:11434/api/chat"
DEFAULT_LLM_MODEL = "qwen3.5:35b"


def grade_answer(
    *,
    question: str,
    student_answer: str,
    answer_key: str | None,
    rubrics: list[dict[str, Any]],
    semantic_results: list[dict[str, Any]],
    max_marks: float | int | None,
    model: str | None = None,
    url: str | None = None,
) -> dict[str, Any]:
    system_prompt = (
        "You are an expert answer evaluation assistant. "
        "Evaluate handwritten answers strictly using the provided rubric, semantic context, and answer key. "
        "Return ONLY JSON without any commentary."
    )
    prompt_lines = [
        f"Question: {question or ''}",
        f"Student answer: {student_answer or ''}",
        f"Number of rubric criteria: {len(rubrics)}",
    ]
    if answer_key:
        prompt_lines.append(f"Expected answer key: {answer_key}")
    prompt_lines.append("Rubrics:")
    for rubric in rubrics:
        criterion = rubric.get("criterion", "")
        marks = rubric.get("marks", 0)
        prompt_lines.append(f"- {criterion} ({marks} mark(s))")
    prompt_lines.append("Semantic analysis results:")
    for item in semantic_results[:10]:
        criterion = item.get("criterion", "")
        score = item.get("similarity_score", 0.0)
        matched = item.get("matched", False)
        prompt_lines.append(f"- {criterion}: similarity={score:.2f}, matched={matched}")
    prompt_lines += [
        "Instructions:",
        "1. Use semantic analysis to understand meaning beyond exact keywords.",
        "2. Review each rubric criterion and decide whether the student answer satisfies it.",
        "3. Return JSON with: question_id, marks_obtained, max_marks, matched_points, missing_points, feedback.",
        "4. JSON example:",
        '{"question_id":"Q1","marks_obtained":3,"max_marks":5,"matched_points":["Sunlight mentioned"],"missing_points":["Chlorophyll"],"feedback":"Answer covers sunlight usage but lacks full process"}',
    ]
    user_prompt = "\n".join(prompt_lines)
    payload = {
        "model": model or DEFAULT_LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": 0, "top_p": 0.1, "repeat_penalty": 1.1},
    }
    try:
        response = requests.post(url or DEFAULT_LLM_URL, json=payload, timeout=1200)
        response.raise_for_status()
        data = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"LLM grading request failed: {exc}") from exc

    content = (data.get("message") or {}).get("content", "")
    if isinstance(content, list):
        content = "".join(str(item) for item in content)
    text = str(content or "").strip()
    try:
        parsed = _safe_parse_json(text)
        if isinstance(parsed, dict):
            question_id = parsed.get("question_id")
            return {
                "question_id": question_id,
                "marks_obtained": parsed.get("marks_obtained", 0),
                "max_marks": parsed.get("max_marks", max_marks or 0),
                "matched_points": parsed.get("matched_points", []),
                "missing_points": parsed.get("missing_points", []),
                "feedback": parsed.get("feedback", ""),
            }
    except Exception as exc:
        raise RuntimeError(f"Failed to parse LLM grading response: {exc}") from exc
    raise RuntimeError("LLM response did not include valid JSON content")


def _safe_parse_json(text: str) -> Any:
    try:
        import json
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        import json
        return json.loads(text[start : end + 1])
    raise ValueError("Unable to parse JSON from LLM response")