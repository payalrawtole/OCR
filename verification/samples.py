SAMPLE_ASSIGNMENT = {
    "assignment_id": "ASSIGN_001",
    "class_name": "10",
    "subject": "Science",
    "questions": [
        {
            "question_id": "Q1",
            "question": "Explain photosynthesis",
            "answer_key": "Photosynthesis is the process where plants prepare food using sunlight",
            "rubrics": [
                {"criterion": "Mention sunlight", "marks": 1},
                {"criterion": "Mention chlorophyll", "marks": 1},
                {"criterion": "Explain glucose formation", "marks": 3},
            ],
            "max_marks": 5,
        },
        {
            "question_id": "Q2",
            "question": "What is the powerhouse of the cell?",
            "answer_key": "Mitochondria",
            "rubrics": [
                {"criterion": "Mention mitochondria", "marks": 2},
                {"criterion": "State it produces ATP", "marks": 1},
            ],
            "max_marks": 3,
        },
    ],
}

SAMPLE_STUDENT_OCR = {
    "student_id": "S001",
    "assignment_id": "ASSIGN_001",
    "uploaded_file_path": "/tmp/uploaded_answer_sheet.pdf",
    "answers": [
        {"question_id": "Q1", "student_answer": "Plants use sunlight to prepare food"},
        {"question_id": "Q2", "student_answer": "Mitochondria helps make energy"},
    ],
}