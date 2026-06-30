import { useMemo } from "react";
import { BarChart3, CheckCircle2, Award } from "lucide-react";
import Panel from "./Panel.jsx";

export default function FinalEvaluationPanel({ evaluation, isProcessing, error, onReevaluate }) {
  const summary = useMemo(() => {
    if (!evaluation) return null;
    const results = Array.isArray(evaluation.results) ? evaluation.results : [];
    const total = Number(evaluation.total_marks ?? results.reduce((sum, item) => sum + (Number(item.max_marks) || 0), 0));
    const obtained = Number(evaluation.obtained_marks ?? results.reduce((sum, item) => sum + (Number(item.marks_obtained) || 0), 0));
    const percentage = total ? Math.round((obtained / total) * 100) : 0;
    return { total, obtained, percentage, results };
  }, [evaluation]);

  return (
    <Panel
      title="Final Evaluation Panel"
      subtitle="Assignment-wise score summary and performance breakdown."
      className="final-panel"
    >
      {isProcessing && !evaluation ? (
        <div className="processing-state">
          <div className="spinner" />
          <h3>Computing final score</h3>
          <p>Aggregating marks and generating feedback.</p>
        </div>
      ) : error && !evaluation ? (
        <div className="error-state">
          <h3>Evaluation failed</h3>
          <p>{error}</p>
          <button className="button secondary" type="button" onClick={onReevaluate}>Retry</button>
        </div>
      ) : !summary ? (
        <div className="empty-state">
          <BarChart3 size={34} />
          <h3>No evaluation data</h3>
          <p>Run evaluation to see scores here.</p>
        </div>
      ) : (
        <div className="final-summary">
          <div className="score-cards">
            <div className="score-card total">
              <Award size={26} />
              <div>
                <span>Total Marks</span>
                <strong>{summary.total}</strong>
              </div>
            </div>
            <div className="score-card obtained">
              <CheckCircle2 size={26} />
              <div>
                <span>Obtained</span>
                <strong>{summary.obtained}</strong>
              </div>
            </div>
            <div className="score-card percentage">
              <BarChart3 size={26} />
              <div>
                <span>Percentage</span>
                <strong>{summary.percentage}%</strong>
              </div>
            </div>
          </div>

          <div className="progress-bar">
            <div className="progress-fill" style={{ width: `${summary.percentage}%` }} />
          </div>

          <section className="question-summary">
            <h3>Question-wise scores</h3>
            <ul>
              {summary.results.map((item, idx) => {
                const questionTotal = Number(item.max_marks ?? 0);
                const questionScore = Number(item.marks_obtained ?? 0);
                const ratio = questionTotal ? Math.round((questionScore / questionTotal) * 100) : 0;
                return (
                  <li key={item.question_id || idx}>
                    <div className="qs-header">
                      <strong>{item.question_id || `Q${idx + 1}`}</strong>
                      <span>{questionScore} / {questionTotal}</span>
                    </div>
                    <div className="progress-bar">
                      <div className="progress-fill" style={{ width: `${ratio}%` }} />
                    </div>
                  </li>
                );
              })}
            </ul>
          </section>
        </div>
      )}
    </Panel>
  );
}

