import re
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from .models import AssignmentCreate, AnswerKeyUpload, EvaluationMapRequest
from .storage import load_collection, save_collection


ASSIGNMENTS = "assignments"
ANSWER_KEYS = "answer_keys"
EVALUATION_MAPPING = "evaluation_mapping"


TAMIL_DIGITS = str.maketrans("௦௧௨௩௪௫௬௭௮௯", "0123456789")


def normalize_text(value: str) -> str:
    value = value or ""
    value = value.translate(TAMIL_DIGITS)
    value = re.sub(r"([අ-ෆa-zA-Z0-9()\-:.])\s+([අ-ෆa-zA-Z0-9()\-:.])", r"\1 \2", value)
    return value.strip()


def format_ocr_answers(raw_text: str) -> list[dict[str, str]]:
    text = normalize_text(raw_text)
    blocks = _split_question_blocks(text)
    if not blocks:
        return [{"question_number": "", "answer": text}] if text.strip() else []
    return [
        {
            "question_number": _coerce_question_number(number),
            "answer": content.strip(),
        }
        for number, content in blocks
    ]


def _split_question_blocks(text: str) -> list[tuple[str, str]]:
    pattern = re.compile(
        r"(?:^|\n)(?:\s*)(?:Q\.?\s*)?(\d+[a-zA-Z]?(?:\([a-zA-Z0-9]+\))?)\s*[).\-:]\s+"
    )
    matches = list(pattern.finditer(text))
    if not matches:
        return []
    blocks: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        number = match.group(1)
        content = text[start:end]
        content = re.sub(r"\s+", " ", content)
        blocks.append((number, content.strip()))
    return blocks


def _coerce_question_number(number: str) -> str:
    number = str(number or "").strip()
    if number and number.upper().startswith("Q"):
        return number
    if number:
        return f"Q{number}"
    return ""


def create_assignment(payload: AssignmentCreate) -> dict[str, Any]:
    assignments = load_collection(ASSIGNMENTS)
    data = payload.model_dump()
    assignments[payload.assignment_id] = data
    save_collection(ASSIGNMENTS, assignments)
    return data


def get_assignment(assignment_id: str) -> dict[str, Any] | None:
    assignments = load_collection(ASSIGNMENTS)
    return assignments.get(assignment_id)


def upload_answer_key(payload: AnswerKeyUpload) -> dict[str, Any]:
    answer_keys = load_collection(ANSWER_KEYS)
    data = payload.model_dump()
    answer_keys[payload.assignment_id] = data
    save_collection(ANSWER_KEYS, answer_keys)
    return data


def get_evaluation_mapping(student_id: str, assignment_id: str) -> dict[str, Any]:
    mappings = load_collection(EVALUATION_MAPPING)
    key = _mapping_key(student_id, assignment_id)
    result = mappings.get(key)
    if not result:
        raise HTTPException(status_code=404, detail="Evaluation mapping not found")
    return result


def map_evaluation(payload: EvaluationMapRequest) -> dict[str, Any]:
    student_ocr = _extract_student_ocr(payload)
    assignment_id = (
        payload.assignment_id
        or student_ocr.get("assignment_id")
        or student_ocr.get("assignment", {}).get("assignment_id")
        or student_ocr.get("json_output", {}).get("assignment_id")
    )
    student_id = (
        payload.student_id
        or student_ocr.get("student_id")
        or student_ocr.get("assignment", {}).get("student_id")
        or student_ocr.get("json_output", {}).get("student_id")
    )
    if not assignment_id:
        raise HTTPException(status_code=400, detail="assignment_id is required")
    if not student_id:
        raise HTTPException(status_code=400, detail="student_id is required")

    assignment = load_collection(ASSIGNMENTS).get(assignment_id)
    if not assignment:
        raise HTTPException(status_code=404, detail="Assignment not found")
    answer_key_payload = load_collection(ANSWER_KEYS).get(assignment_id)
    if not answer_key_payload:
        raise HTTPException(status_code=404, detail="Answer key not found")

    questions = assignment.get("questions") or []
    answer_keys = answer_key_payload.get("answer_keys") or []
    student_answers = _student_answers_from_payload(payload, student_ocr)

    key_by_question_id = {
        _normalize_id(item.get("question_id")): item
        for item in answer_keys
        if _normalize_id(item.get("question_id"))
    }
    key_by_number = {
        _question_number(item): item
        for item in answer_keys
        if _question_number(item)
    }
    answer_by_question_id = {
        _normalize_id(item.get("question_id")): item
        for item in student_answers
        if _normalize_id(item.get("question_id"))
    }
    answer_by_number = {
        _question_number(item): item
        for item in student_answers
        if _question_number(item)
    }

    used_student_indexes: set[int] = set()
    evaluation_items = []
    for question in questions:
        question_id = _display_question_id(question)
        question_number = _question_number(question)
        normalized_question_id = _normalize_id(question.get("question_id"))

        key_item = None
        if normalized_question_id:
            key_item = key_by_question_id.get(normalized_question_id)
        if key_item is None and question_number:
            key_item = key_by_number.get(question_number)

        student_item = None
        if normalized_question_id:
            student_item = answer_by_question_id.get(normalized_question_id)
        if student_item is None and question_number:
            student_item = answer_by_number.get(question_number)
        if student_item is not None:
            used_student_indexes.add(id(student_item))

        student_answer = _student_answer_text(student_item)
        answer_key = (key_item or {}).get("expected_answer")
        evaluation_items.append(
            {
                "question_id": question_id,
                "question": question.get("question_text"),
                "student_answer": student_answer,
                "answer_key": answer_key,
                "max_marks": question.get("max_marks"),
                "mapping_status": _mapping_status(student_answer, answer_key),
            }
        )

    question_ids = {
        _normalize_id(question.get("question_id"))
        for question in questions
        if _normalize_id(question.get("question_id"))
    }
    question_numbers = {_question_number(question) for question in questions if _question_number(question)}
    for student_item in student_answers:
        if id(student_item) in used_student_indexes:
            continue
        normalized_id = _normalize_id(student_item.get("question_id"))
        number = _question_number(student_item)
        if normalized_id in question_ids or number in question_numbers:
            continue
        evaluation_items.append(
            {
                "question_id": _display_question_id(student_item),
                "question": None,
                "student_answer": _student_answer_text(student_item),
                "answer_key": None,
                "max_marks": None,
                "mapping_status": "extra_student_answer",
            }
        )

    used_key_ids = {
        _normalize_id(question.get("question_id"))
        for question in questions
        if _normalize_id(question.get("question_id"))
    }
    used_key_numbers = {_question_number(question) for question in questions if _question_number(question)}
    for key_item in answer_keys:
        normalized_id = _normalize_id(key_item.get("question_id"))
        number = _question_number(key_item)
        if normalized_id in used_key_ids or number in used_key_numbers:
            continue
        evaluation_items.append(
            {
                "question_id": _display_question_id(key_item),
                "question": None,
                "student_answer": None,
                "answer_key": key_item.get("expected_answer"),
                "max_marks": None,
                "mapping_status": "extra_answer_key",
            }
        )

    result = {
        "assignment_id": assignment_id,
        "student_id": student_id,
        "evaluation_items": evaluation_items,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    mappings = load_collection(EVALUATION_MAPPING)
    mappings[_mapping_key(student_id, assignment_id)] = result
    save_collection(EVALUATION_MAPPING, mappings)
    return result


def _extract_student_ocr(payload: EvaluationMapRequest) -> dict[str, Any]:
    if payload.student_ocr:
        return payload.student_ocr
    return payload.model_dump(exclude_none=True)


def _student_answers_from_payload(
    payload: EvaluationMapRequest,
    student_ocr: dict[str, Any],
) -> list[dict[str, Any]]:
    if payload.answers is not None:
        return [item.model_dump() for item in payload.answers]
    answers = student_ocr.get("answers")
    if not answers:
        answers = student_ocr.get("assignment", {}).get("answers")
    if not answers:
        answers = student_ocr.get("json_output", {}).get("answers")
    return answers if isinstance(answers, list) else []


def _normalize_id(value: Any) -> str:
    return str(value or "").strip().upper()


def _question_number(item: dict[str, Any] | None) -> str:
    if not item:
        return ""
    raw = item.get("question_number") or item.get("question_id") or ""
    match = re.search(r"(\d+)", str(raw))
    return match.group(1) if match else ""


def _display_question_id(item: dict[str, Any]) -> str:
    question_id = str(item.get("question_id") or "").strip()
    if question_id:
        return question_id
    number = _question_number(item)
    return f"Q{number}" if number else "unmapped"


def _student_answer_text(item: dict[str, Any] | None) -> str | None:
    if not item:
        return None
    text = item.get("student_answer")
    if text is None:
        text = item.get("answer")
    if text is None:
        return None
    return str(text).strip()


def _mapping_status(student_answer: str | None, answer_key: str | None) -> str:
    has_student_answer = bool((student_answer or "").strip())
    has_answer_key = bool((answer_key or "").strip())
    if has_student_answer and has_answer_key:
        return "matched"
    if not has_student_answer and has_answer_key:
        return "missing_student_answer"
    if has_student_answer and not has_answer_key:
        return "missing_answer_key"
    return "unanswered"


def _mapping_key(student_id: str, assignment_id: str) -> str:
    return f"{assignment_id}::{student_id}"
