from __future__ import annotations

from fastapi.testclient import TestClient

from backend import app
from verification.samples import SAMPLE_ASSIGNMENT, SAMPLE_STUDENT_OCR

client = TestClient(app)


def run_evaluation_pipeline():
    assignment = SAMPLE_ASSIGNMENT
    student_ocr = SAMPLE_STUDENT_OCR

    assignment_response = client.post("/assignment/upload", json=assignment)
    assert assignment_response.status_code == 200, assignment_response.text
    assignment_payload = assignment_response.json()
    assert assignment_payload["assignment_id"] == assignment["assignment_id"]

    evaluation_request = {
        "student_id": student_ocr.get("student_id", "S001"),
        "assignment_id": assignment["assignment_id"],
        "student_ocr": student_ocr,
    }
    evaluation_response = client.post("/evaluation/run", json=evaluation_request)
    assert evaluation_response.status_code == 200, evaluation_response.text
    evaluation = evaluation_response.json()

    assert evaluation["student_id"] == evaluation_request["student_id"]
    assert evaluation["assignment_id"] == evaluation_request["assignment_id"]
    assert len(evaluation["results"]) == len(assignment["questions"])

    total_marks = 0.0
    obtained_marks = 0.0
    for result_item in evaluation["results"]:
        assert "question_id" in result_item
        assert "max_marks" in result_item and result_item["max_marks"] is not None
        assert "marks_obtained" in result_item and result_item["marks_obtained"] is not None
        assert "matched_points" in result_item
        assert "missing_points" in result_item
        assert "feedback" in result_item
        assert "semantic_results" in result_item
        assert result_item["max_marks"] >= result_item["marks_obtained"]
        total_marks += float(result_item["max_marks"])
        obtained_marks += float(result_item["marks_obtained"])

    assert evaluation["total_marks"] == total_marks
    assert evaluation["obtained_marks"] == obtained_marks

    saved = client.get(
        f"/evaluation/result/{evaluation_request['student_id']}/{evaluation_request['assignment_id']}"
    )
    assert saved.status_code == 200
    stored = saved.json()
    assert stored["assignment_id"] == evaluation_request["assignment_id"]
    assert stored["obtained_marks"] == evaluation["obtained_marks"]

    print("Evaluation pipeline OK")
    print("Saved evaluation:", stored)


if __name__ == "__main__":
    run_evaluation_pipeline()