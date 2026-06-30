import { FileText } from "lucide-react";
import { useMemo, useState } from "react";
import Panel from "./Panel.jsx";

export default function QuestionEvaluationView({ evaluationItem, semanticCard, isProcessing }) {
  const item = evaluationItem || {};
  const {
    question_id,
    question,
    ocr_text,
    student_answer,
    answer_key,
    rubrics,
    max_marks,
    marks_obtained,
    matched_points,
    missing_points,
    feedback,
    semantic_results,
    mapping_status,
    mapping_reason,
    stages,
  } = item;
  const [expanded, setExpanded] = useState({});

  const normalized = useMemo(() => {
    const list = Array.isArray(semantic_results) ? semantic_results : [];
    return list.map((entry) => {
      const criterion = typeof entry === "string" ? entry : entry.criterion || "criterion";
      const score =
        typeof entry === "object" && typeof entry.similarity_score === "number"
          ? entry.similarity_score
          : null;
      const matched = typeof entry === "object" ? Boolean(entry.matched) : null;
      return { criterion, score, matched };
    });
  }, [semantic_results]);

  const status = useMemo(() => {
    if (isProcessing) return "Processing";
    if (!item) return "Idle";
    if (mapping_status === "missing_student_answer") return "Needs Review";
    if (typeof marks_obtained === "number" && typeof max_marks === "number" && marks_obtained < max_marks)
      return "Needs Review";
    return "Evaluated";
  }, [item, isProcessing, marks_obtained, max_marks, mapping_status]);

  const avgSimilarity = useMemo(() => {
    const scores = normalized.map((value) => value.score).filter((value) => typeof value === "number");
    if (!scores.length) return null;
    return Math.round((scores.reduce((sum, value) => sum + value, 0) / scores.length) * 100);
  }, [normalized]);

  const toggle = (key) => setExpanded((prev) => ({ ...prev, [key]: !prev[key] }));

  return (
    <Panel
      title={question_id || "Question"}
      subtitle={`Status: ${mapping_status || "pending"}${mapping_reason ? ` · ${mapping_reason}` : ""}`}
      className="question-panel detail"
    >
      <div className="traceable-card">
        <section className="evaluation-block hero-block">
          <div className="meta-stack compact">
            <div>
              <span>Mapped Question</span>
              <strong>{question_id || "Not mapped"}</strong>
            </div>
            <div>
              <span>Marks</span>
              <strong>
                {marks_obtained ?? "-"} / {max_marks ?? "-"}
              </strong>
            </div>
            <div>
              <span>Status</span>
              <strong>{mapping_status || "Unknown"}</strong>
            </div>
          </div>
          {question ? <p className="question-text">{question}</p> : <p className="empty-hint">No assignment question found.</p>}
        </section>

        <section className="evaluation-block">
          <span className="block-label">OCR Extracted Text</span>
          <pre className="ocr-text">{ocr_text || student_answer || "No OCR text available."}</pre>
        </section>

        <section className="evaluation-block">
          <span className="block-label">Question Mapping</span>
          <div className="meta-stack">
            <div>
              <span>Why this question</span>
              <strong>{mapping_reason || "No mapping rationale available."}</strong>
            </div>
            <div>
              <span>OCR answer</span>
              <strong>{student_answer || "No student answer found."}</strong>
            </div>
          </div>
        </section>

        <section className="evaluation-block">
          <span className="block-label">Reference Answer</span>
          <p>{answer_key || "Not provided"}</p>
        </section>

        <section className="evaluation-block">
          <span className="block-label">Rubric Evaluation</span>
          <ul className="rubric-list">
            {(rubrics || []).length ? (
              (rubrics || []).map((rubric, idx) => {
                const criterion = typeof rubric === "string" ? rubric : rubric.criterion || rubric.text || `Rubric ${idx + 1}`;
                const rubricMarks = typeof rubric === "object" ? rubric.marks ?? rubric.weight ?? rubric.max_marks ?? null : null;
                const semantic = normalized[idx] || null;
                const score = semantic && typeof semantic.score === "number" ? Math.round(semantic.score * 100) : null;
                const matched = semantic ? Boolean(semantic.matched) : null;
                return (
                  <li key={idx}>
                    <div className="rubric-line">
                      <span className={`rubric-pill ${matched === true ? "matched" : matched === false ? "missing" : ""}`}>{criterion}</span>
                      {rubricMarks !== null ? <span className="score-chip">{rubricMarks} marks</span> : null}
                    </div>
                    <div className="rubric-line secondary">
                      <span className="muted-text">
                        {matched === true ? "Matched in student answer" : matched === false ? "Not found in student answer" : "No semantic score"}
                      </span>
                      <span className="score-chip">{score !== null ? `${score}%` : "-"}</span>
                    </div>
                  </li>
                );
              })
            ) : (
              <li className="empty-hint">No rubric defined.</li>
            )}
          </ul>
        </section>
        <section className="evaluation-block">
          <span className="block-label">Semantic Matching</span>
          <div className="score-strip">
            <div className="score-chip">
              <span className="score-label">Average similarity</span>
              <span className="score-value">{avgSimilarity !== null ? `${avgSimilarity}%` : "-"}</span>
            </div>
          </div>
          {Array.isArray(semantic_results) && semantic_results.length ? (
            <ul className="semantic-list">
              {semantic_results.map((entry, idx) => (
                <li key={`${entry.criterion || idx}`}>
                  <span>{entry.criterion || `Criterion ${idx + 1}`}</span>
                  <strong>{typeof entry.similarity_score === "number" ? `${Math.round(entry.similarity_score * 100)}%` : "-"}</strong>
                </li>
              ))}
            </ul>
          ) : null}
        </section>

        <section className="evaluation-block">
          <span className="block-label">LLM Evaluation</span>
          <div className="meta-chips">
            <span className="chip matched">Matched: {Array.isArray(matched_points) ? matched_points.length : 0}</span>
            <span className="chip missing">Missing: {Array.isArray(missing_points) ? missing_points.length : 0}</span>
          </div>
          <div className="score-row">
            <span className="score-label">Marks</span>
            <span className="score-value">{marks_obtained ?? "-"} / {max_marks ?? "-"}</span>
          </div>
          <div className="answer-grid">
            <div>
              <span className="block-label subtle">Matched Points</span>
              <ul className="bullet-list">
                {(matched_points || []).length ? matched_points.map((point, idx) => <li key={idx}>{point}</li>) : <li className="empty-hint">None matched</li>}
              </ul>
            </div>
            <div>
              <span className="block-label subtle">Missing Points</span>
              <ul className="bullet-list">
                {(missing_points || []).length ? missing_points.map((point, idx) => <li key={idx}>{point}</li>) : <li className="empty-hint">None missing</li>}
              </ul>
            </div>
          </div>
          <p className="feedback">{feedback || "No feedback generated."}</p>
        </section>

        <section className="evaluation-block">
          <span className="block-label">Evaluation Stages</span>
          <div className="stage-row">
            <span className={`chip ${stages?.ocr ? "matched" : "missing"}`}>OCR {stages?.ocr ? "done" : "missing"}</span>
            <span className={`chip ${stages?.mapping ? "matched" : "missing"}`}>Mapping {stages?.mapping ? "done" : "missing"}</span>
            <span className={`chip ${stages?.semantic ? "matched" : "missing"}`}>Semantic {stages?.semantic ? "done" : "missing"}</span>
            <span className={`chip ${stages?.llm ? "matched" : "missing"}`}>Grading {stages?.llm ? "done" : "missing"}</span>
          </div>
        </section>
      </div>
    </Panel>
  );
}
