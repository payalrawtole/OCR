from __future__ import annotations

import re
from typing import Any

from evaluation.embedding import cosine_similarity, get_embedding
from evaluation.llm import grade_answer
from evaluation.storage import get_assignment, get_evaluation, get_question_evaluation, save_evaluation, save_student_submission
from evaluation.models import EvaluationRequest

SIMILARITY_THRESHOLD = 0.75


def evaluate_assignment(payload: EvaluationRequest) -> dict[str, Any]:
    student_ocr = _extract_student_ocr(payload)
    student_id = payload.student_id or _extract_labeled_id(student_ocr, "student", "S001")
    assignment_id = payload.assignment_id or _extract_labeled_id(student_ocr, "assignment", "A101")

    assignment = get_assignment(assignment_id)
    if not assignment:
        raise ValueError("Assignment not found. Upload assignment JSON first.")

    answers = _extract_answers(payload, student_ocr)
    questions = assignment.get("questions") or []
    if not questions:
        raise ValueError("Assignment has no questions defined.")

    mapped_questions = _map_questions(questions, answers)
    evaluation_items: list[dict[str, Any]] = []

    for mapped in mapped_questions:
        question_id = mapped["question_id"]
        question = mapped.get("question") or ""
        student_answer = mapped.get("student_answer") or ""
        answer_key = mapped.get("answer_key") or ""
        rubrics = mapped.get("rubrics") or []
        max_marks = mapped.get("max_marks") or sum(rubric.get("marks", 0) for rubric in rubrics)
        answer_key_for_embedding = answer_key or question
        mapping_status = mapped.get("mapping_status")
        ocr_text = _build_ocr_text(student_ocr, question_id, student_answer)

        semantic_criterion_results: list[dict[str, Any]] = []
        semantic_answer_key_score = 0.0
        if student_answer:
            student_embedding = get_embedding(student_answer)
            criterion_embeddings = {
                rubric.get("criterion", ""): get_embedding(rubric.get("criterion", ""))
                for rubric in rubrics
            }
            answer_key_embedding = get_embedding(answer_key_for_embedding)
            semantic_criterion_results = [
                {
                    "criterion": criterion,
                    "similarity_score": round(cosine_similarity(student_embedding, embedding), 4),
                    "matched": cosine_similarity(student_embedding, embedding) >= SIMILARITY_THRESHOLD,
                }
                for criterion, embedding in criterion_embeddings.items()
                if embedding
            ]
            semantic_answer_key_score = round(
                cosine_similarity(student_embedding, answer_key_embedding), 4
            )

        llm_result: dict[str, Any] = {}
        try:
            llm_result = grade_answer(
                question=question,
                student_answer=student_answer,
                answer_key=answer_key,
                rubrics=rubrics,
                semantic_results=semantic_criterion_results,
                max_marks=max_marks,
            )
        except Exception as exc:
            llm_result = {
                "question_id": question_id,
                "marks_obtained": 0,
                "max_marks": max_marks or 0,
                "matched_points": [],
                "missing_points": [rubric.get("criterion") for rubric in rubrics],
                "feedback": f"Automated grading failed: {exc}",
            }

        evaluation_items.append(
            {
                "question_id": question_id,
                "question": question,
                "ocr_text": ocr_text,
                "student_answer": student_answer,
                "answer_key": answer_key,
                "rubrics": rubrics,
                "max_marks": max_marks,
                "marks_obtained": llm_result.get("marks_obtained"),
                "matched_points": llm_result.get("matched_points", []),
                "missing_points": llm_result.get("missing_points", []),
                "feedback": llm_result.get("feedback"),
                "semantic_results": semantic_criterion_results,
                "semantic_answer_key_score": semantic_answer_key_score,
                "mapping_status": mapping_status,
                "mapping_reason": _mapping_reason(mapping_status, student_answer, answer_key),
                "stages": {
                    "ocr": bool(ocr_text),
                    "mapping": mapping_status == "matched",
                    "semantic": bool(semantic_criterion_results),
                    "llm": bool(llm_result),
                },
            }
        )

    total_marks = sum(float(item.get("max_marks") or 0) for item in evaluation_items)
    obtained_marks = sum(float(item.get("marks_obtained") or 0) for item in evaluation_items)
    result = {
        "student_id": student_id,
        "assignment_id": assignment_id,
        "results": evaluation_items,
        "total_marks": total_marks,
        "obtained_marks": obtained_marks,
    }

    upload = student_ocr.get("uploaded_file_path")
    if upload:
        save_student_submission(
            {
                "student_id": student_id,
                "assignment_id": assignment_id,
                "uploaded_file_path": upload,
                "extracted_answers": answers,
            }
        )
    save_evaluation(result)
    existing = get_evaluation(student_id, assignment_id)
    return existing or result


def _extract_student_ocr(payload: EvaluationRequest) -> dict[str, Any]:
    if payload.student_ocr:
        return payload.student_ocr
    return payload.model_dump(exclude_none=True)


def _extract_labeled_id(student_ocr: dict[str, Any], label: str, default: str) -> str:
    pattern = re.compile(
        rf"(?im)^\s*{re.escape(label)}\s*(?:id)?\s*[:#-]?\s*([A-Za-z0-9_-]+)\b"
    )
    for value in (
        student_ocr.get(f"{label}_id"),
        student_ocr.get(label, {}).get(f"{label}_id"),
        student_ocr.get("assignment", {}).get(f"{label}_id"),
        student_ocr.get("json_output", {}).get(f"{label}_id"),
    ):
        if value:
            return str(value).strip()
    return default


def _extract_answers(payload: EvaluationRequest, student_ocr: dict[str, Any]) -> list[dict[str, Any]]:
    if payload.answers:
        return [item if isinstance(item, dict) else item.model_dump() for item in payload.answers]
    answers = (
        student_ocr.get("answers")
        or student_ocr.get("assignment", {}).get("answers")
        or student_ocr.get("json_output", {}).get("answers")
        or []
    )
    return answers if isinstance(answers, list) else []


def _map_questions(questions: list[dict[str, Any]], answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    key_by_question_id = {_normalize_id(q.get("question_id")): q for q in questions if _normalize_id(q.get("question_id"))}
    key_by_number = {_question_number(q): q for q in questions if _question_number(q)}
    answer_by_question_id = {_normalize_id(a.get("question_id")): a for a in answers if _normalize_id(a.get("question_id"))}
    answer_by_number = {_question_number(a): a for a in answers if _question_number(a)}
    used_answer_indexes: set[int] = set()
    results: list[dict[str, Any]] = []

    for question in questions:
        question_id = _display_question_id(question)
        question_number = _question_number(question)
        normalized_question_id = _normalize_id(question.get("question_id"))

        answer_item = answer_by_question_id.get(normalized_question_id)
        if answer_item is None and question_number:
            answer_item = answer_by_number.get(question_number)
        if answer_item is not None:
            used_answer_indexes.add(id(answer_item))

        results.append(
            {
                "question_id": question_id,
                "question": question.get("question"),
                "student_answer": _student_answer_text(answer_item),
                "answer_key": question.get("answer_key"),
                "rubrics": question.get("rubrics") or [],
                "max_marks": question.get("max_marks"),
                "mapping_status": _mapping_status(_student_answer_text(answer_item), question.get("answer_key")),
            }
        )

    for index, answer_item in enumerate(answers):
        if id(answer_item) in used_answer_indexes:
            continue
        normalized_id = _normalize_id(answer_item.get("question_id"))
        number = _question_number(answer_item)
        if normalized_id in key_by_question_id or number in key_by_number:
            continue
        results.append(
            {
                "question_id": _display_question_id(answer_item),
                "question": None,
                "student_answer": _student_answer_text(answer_item),
                "answer_key": None,
                "rubrics": [],
                "max_marks": None,
                "mapping_status": "extra_student_answer",
            }
        )

    return results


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
    for key in ("student_answer", "answer", "text"):
        text = item.get(key)
        if text:
            return str(text).strip()
    return None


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


def _build_ocr_text(student_ocr: dict[str, Any], question_id: str, student_answer: str | None) -> str | None:
    answers = student_ocr.get("answers")
    if not isinstance(answers, list):
        answers = (
            student_ocr.get("assignment", {}).get("answers")
            or student_ocr.get("json_output", {}).get("answers")
            or []
        )
    for item in answers:
        if _display_question_id(item) == question_id or _normalize_id(item.get("question_id")) == _normalize_id(question_id):
            text = _student_answer_text(item)
            if text:
                return text
    return student_answer or student_ocr.get("markdown") or student_ocr.get("text") or student_ocr.get("raw_text")


def _mapping_reason(mapping_status: str | None, student_answer: str | None, answer_key: str | None) -> str:
    if mapping_status == "matched":
        return "Student answer was matched to an assignment question with a reference answer."
    if mapping_status == "missing_student_answer":
        return "The question exists in the assignment, but no OCR-extracted student answer was found."
    if mapping_status == "missing_answer_key":
        return "A student answer was found, but no answer key or rubric was provided for grading."
    if mapping_status == "extra_student_answer":
        return "OCR found an answer that could not be matched to any known assignment question."
    return "The question could not be confidently mapped from the available OCR and assignment data."
