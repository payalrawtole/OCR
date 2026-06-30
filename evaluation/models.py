from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class AssignmentUpload(BaseModel):
    assignment_id: str
    class_name: str | None = None
    subject: str | None = None
    questions: list[dict[str, Any]] = Field(default_factory=list)


class EvaluationRequest(BaseModel):
    student_id: str
    assignment_id: str
    student_ocr: dict[str, Any] | None = None
    answers: list[dict[str, Any]] | None = None


class SemanticScore(BaseModel):
    question_id: str
    criterion: str
    similarity_score: float
    matched: bool


class QuestionEvaluation(BaseModel):
    question_id: str
    question: str | None = None
    ocr_text: str | None = None
    student_answer: str | None = None
    answer_key: str | None = None
    rubrics: list[dict[str, Any]] = Field(default_factory=list)
    max_marks: float | int | None = None
    marks_obtained: float | int | None = None
    matched_points: list[str] = Field(default_factory=list)
    missing_points: list[str] = Field(default_factory=list)
    feedback: str | None = None
    semantic_results: list[SemanticScore] = Field(default_factory=list)
    semantic_answer_key_score: float | None = None
    mapping_status: str | None = None
    stages: dict[str, bool] = Field(default_factory=dict)


class EvaluationResult(BaseModel):
    student_id: str
    assignment_id: str
    results: list[QuestionEvaluation] = Field(default_factory=list)
    total_marks: float | int | None = None
    obtained_marks: float | int | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class QuestionRecord(BaseModel):
    assignment_id: str
    student_id: str
    question_id: str
    ocr_text: str | None = None
    student_answer: str | None = None
    answer_key: str | None = None
    rubric_results: list[dict[str, Any]] = Field(default_factory=list)
    semantic_score: float | None = None
    llm_marks: float | int | None = None
    llm_max_marks: float | int | None = None
    feedback: str | None = None
    stages: dict[str, bool] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
