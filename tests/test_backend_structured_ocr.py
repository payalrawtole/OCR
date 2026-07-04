from backend import (
    build_assignment_json,
    build_ollama_page_response,
    extract_structured_answers,
)


def test_extract_structured_answers_supports_common_question_formats():
    raw_text = "Q1. First answer\nQ.2 Second answer\n1(a) Third answer\nII. Fourth answer"

    structured = extract_structured_answers(raw_text)

    assert [item["question_id"] for item in structured] == ["Q1", "Q2", "Q1a", "II"]
    assert structured[0]["answer"].startswith("First")


def test_build_assignment_json_adds_versioned_metadata():
    payload = build_assignment_json(
        "Student ID: S001\nRoll Number: 12345\nQ1. Alpha",
        [{"question_id": "Q1", "answer": "Alpha"}],
        student_id="S001",
        page_results=[{"page": 1, "text": "Q1. Alpha", "markdown": "Q1. Alpha", "layout_blocks": []}],
    )

    assert payload["schema_version"] == "1.1"
    assert payload["metadata"]["student_id"] == "S001"
    assert payload["answers"][0]["page"] == 1


def test_parse_answer_sheet_items_extracts_question_labels():
    raw_text = "1) B) cell\n2) C) presence of a well-defined nucleus\n"
    structured = extract_structured_answers(raw_text)

    assert len(structured) == 2
    assert structured[0]["question_number"] == "1"
    assert structured[0]["question_id"] == "B"
    assert structured[0]["answer"] == "cell"
    assert structured[1]["question_number"] == "2"
    assert structured[1]["question_id"] == "C"
    assert "presence of a well-defined nucleus" in structured[1]["answer"]


def test_build_ollama_page_response_strips_header_footer_lines():
    page = build_ollama_page_response(1, "Name: A\nPage 1\nQ1. Answer", None)

    assert page["text"] == "Q1. Answer"
    assert page["markdown"] == "Q1. Answer"
    assert page["raw"][0]["markdown"] == "Name: A\nPage 1\nQ1. Answer"


def test_extract_structured_answers_skips_numbered_list_noise_in_answer():
    raw_text = "Q1. First answer\n1. continued answer line\n2. more answer text"

    structured = extract_structured_answers(raw_text)

    assert len(structured) == 1
    assert structured[0]["question_id"] == "Q1"
    assert "continued answer line" in structured[0]["answer"]


def test_extract_structured_answers_matches_numeric_question_at_start_of_document():
    raw_text = "1. First answer\n2. Second answer"

    structured = extract_structured_answers(raw_text)

    assert [item["question_id"] for item in structured] == ["Q1", "Q2"]


def test_extract_structured_answers_uses_numeric_markers_as_boundaries():
    raw_text = "1) B) first answer line one\ncontinued line two\n2) C) second answer line one\ncontinued line two"

    structured = extract_structured_answers(raw_text)

    assert len(structured) == 2
    assert structured[0]["question_number"] == "1"
    assert structured[0]["question_id"] == "B"
    assert "first answer line one continued line two" in structured[0]["answer"]
    assert structured[1]["question_number"] == "2"
    assert structured[1]["question_id"] == "C"
