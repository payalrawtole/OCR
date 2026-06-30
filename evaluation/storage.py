from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

try:
    from pymongo import MongoClient
    MONGO_URI = "mongodb://localhost:27017"
    DB_NAME = "answer_evaluation"
    _client: MongoClient | None = None
except Exception:  # pragma: no cover - optional dependency guard
    MongoClient = None  # type: ignore[misc,assignment]
    MONGO_URI = ""
    DB_NAME = "answer_evaluation"
    _client = None


def _is_mongodb_available() -> bool:
    if MongoClient is None:
        return False
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=1500)
        client.admin.command("ping")
        client.close()
        return True
    except Exception:
        return False


_MEMORY_STORE: dict[str, dict[str, Any]] = {}


def _memory_key(collection: str, key: str) -> str:
    return f"{collection}::{key}"


def get_client() -> Any:
    global _client
    if _client is None:
        if not _is_mongodb_available():
            return None
        _client = MongoClient(MONGO_URI)
    return _client


def get_database() -> Any:
    client = get_client()
    if client is None:
        return None
    return client[DB_NAME]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_assignment(payload: dict[str, Any]) -> dict[str, Any]:
    now = _now_iso()
    payload["created_at"] = now
    payload["updated_at"] = now
    db = get_database()
    if db is not None:
        db["assignments"].update_one(
            {"assignment_id": payload["assignment_id"]},
            {"$set": payload},
            upsert=True,
        )
        return payload
    _MEMORY_STORE[_memory_key("assignments", payload["assignment_id"])] = payload
    return payload


def get_assignment(assignment_id: str) -> dict[str, Any] | None:
    db = get_database()
    if db is not None:
        return db["assignments"].find_one({"assignment_id": assignment_id}, {"_id": False})
    return _MEMORY_STORE.get(_memory_key("assignments", assignment_id))


def save_student_submission(payload: dict[str, Any]) -> dict[str, Any]:
    now = _now_iso()
    payload["created_at"] = now
    db = get_database()
    key = f"{payload['student_id']}::{payload['assignment_id']}"
    if db is not None:
        db["student_submissions"].update_one(
            {"student_id": payload["student_id"], "assignment_id": payload["assignment_id"]},
            {"$set": payload},
            upsert=True,
        )
        return payload
    _MEMORY_STORE[_memory_key("student_submissions", key)] = payload
    return payload


def save_stage_result(collection: str, payload: dict[str, Any]) -> dict[str, Any]:
    now = _now_iso()
    payload["created_at"] = payload.get("created_at") or now
    payload["updated_at"] = now
    student_id = str(payload.get("student_id") or "")
    assignment_id = str(payload.get("assignment_id") or "")
    stage = str(payload.get("stage") or collection)
    key = str(payload.get("key") or f"{student_id}::{assignment_id}::{stage}")
    db = get_database()
    if db is not None:
        db[collection].update_one({"key": key}, {"$set": {**payload, "key": key}}, upsert=True)
        return {**payload, "key": key}
    _MEMORY_STORE[_memory_key(collection, key)] = {**payload, "key": key}
    return {**payload, "key": key}


def get_student_submission(student_id: str, assignment_id: str) -> dict[str, Any] | None:
    db = get_database()
    key = f"{student_id}::{assignment_id}"
    if db is not None:
        return db["student_submissions"].find_one(
            {"student_id": student_id, "assignment_id": assignment_id},
            {"_id": False},
        )
    return _MEMORY_STORE.get(_memory_key("student_submissions", key))


def save_evaluation(payload: dict[str, Any]) -> dict[str, Any]:
    now = _now_iso()
    payload["created_at"] = now
    db = get_database()
    key = f"{payload['student_id']}::{payload['assignment_id']}"
    if db is not None:
        db["evaluations"].update_one(
            {"student_id": payload["student_id"], "assignment_id": payload["assignment_id"]},
            {"$set": payload},
            upsert=True,
        )
    else:
        _MEMORY_STORE[_memory_key("evaluations", key)] = payload
    for item in payload.get("results") or []:
        question_id = item.get("question_id") or "unknown"
        record_key = f"{payload['student_id']}::{payload['assignment_id']}::{question_id}"
        save_stage_result(
            "mapped_answers",
            {
                "key": record_key,
                "stage": "mapping",
                "assignment_id": payload["assignment_id"],
                "student_id": payload["student_id"],
                "question_id": question_id,
                "question": item.get("question"),
                "student_answer": item.get("student_answer"),
                "answer_key": item.get("answer_key"),
                "rubrics": item.get("rubrics") or [],
                "max_marks": item.get("max_marks"),
                "mapping_status": item.get("mapping_status"),
            },
        )
        save_stage_result(
            "semantic_results",
            {
                "key": record_key,
                "stage": "semantic",
                "assignment_id": payload["assignment_id"],
                "student_id": payload["student_id"],
                "question_id": question_id,
                "answer_key_similarity": item.get("semantic_answer_key_score"),
                "rubric_matches": item.get("semantic_results") or [],
            },
        )
        save_stage_result(
            "final_grading_results",
            {
                "key": record_key,
                "stage": "llm_grading",
                "assignment_id": payload["assignment_id"],
                "student_id": payload["student_id"],
                "question_id": question_id,
                "marks_obtained": item.get("marks_obtained"),
                "max_marks": item.get("max_marks"),
                "matched_points": item.get("matched_points") or [],
                "missing_points": item.get("missing_points") or [],
                "feedback": item.get("feedback"),
            },
        )
        record = {
            "assignment_id": payload["assignment_id"],
            "student_id": payload["student_id"],
            "question_id": question_id,
            "ocr_text": item.get("ocr_text"),
            "student_answer": item.get("student_answer"),
            "answer_key": item.get("answer_key"),
            "rubric_results": item.get("semantic_results") or [],
            "semantic_score": item.get("semantic_answer_key_score"),
            "llm_marks": item.get("marks_obtained"),
            "llm_max_marks": item.get("max_marks"),
            "feedback": item.get("feedback"),
            "stages": item.get("stages") or {},
        }
        if db is not None:
            db["question_evaluations"].update_one(
                {"assignment_id": record["assignment_id"], "student_id": record["student_id"], "question_id": record["question_id"]},
                {"$set": record},
                upsert=True,
            )
        else:
            _MEMORY_STORE[_memory_key("question_evaluations", record_key)] = record
    return payload


def get_evaluation(student_id: str, assignment_id: str) -> dict[str, Any] | None:
    db = get_database()
    key = f"{student_id}::{assignment_id}"
    if db is not None:
        return db["evaluations"].find_one(
            {"student_id": student_id, "assignment_id": assignment_id},
            {"_id": False},
        )
    return _MEMORY_STORE.get(_memory_key("evaluations", key))


def get_question_evaluation(student_id: str, assignment_id: str, question_id: str) -> dict[str, Any] | None:
    db = get_database()
    record_key = f"{student_id}::{assignment_id}::{question_id}"
    if db is not None:
        return db["question_evaluations"].find_one(
            {"student_id": student_id, "assignment_id": assignment_id, "question_id": question_id},
            {"_id": False},
        )
    return _MEMORY_STORE.get(_memory_key("question_evaluations", record_key))
