from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class AssignmentQuestion(BaseModel):
    question_id: str | None = None
    question_number: str | None = None
    question_text: str | None = None
    max_marks: float | int | None = None


class AssignmentCreate(BaseModel):
    assignment_id: str | None = None
    title: str | None = None
    subject: str | None = None
    questions: list[AssignmentQuestion] | None = None


class AnswerKeyItem(BaseModel):
    question_id: str | None = None
    question_number: str | None = None
    expected_answer: str


class AnswerKeyUpload(BaseModel):
    assignment_id: str
    answer_keys: list[AnswerKeyItem] = Field(default_factory=list)


class StudentAnswer(BaseModel):
    question_id: str | None = None
    question_number: str | None = None
    student_answer: str | None = None
    answer: str | None = None


class StudentOcrPayload(BaseModel):
    assignment_id: str | None = None
    student_id: str | None = None
    answers: list[StudentAnswer] = Field(default_factory=list)


class EvaluationMapRequest(BaseModel):
    assignment_id: str | None = None
    student_id: str | None = None
    student_ocr: dict[str, Any] | None = None
    answers: list[StudentAnswer] | None = None


class EvaluationItem(BaseModel):
    question_id: str
    question: str | None = None
    student_answer: str | None = None
    answer_key: str | None = None
    max_marks: float | int | None = None
    mapping_status: str


class EvaluationMapping(BaseModel):
    assignment_id: str
    student_id: str
    evaluation_items: list[EvaluationItem]
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
