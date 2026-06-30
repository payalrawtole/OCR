import { useMemo, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  FileUp,
  Layers3,
  ListChecks,
  PlayCircle,
  Sparkles,
} from "lucide-react";
import DocumentViewer from "../components/DocumentViewer.jsx";
import FinalEvaluationPanel from "../components/FinalEvaluationPanel.jsx";
import OcrExtractionView from "../components/OcrExtractionView.jsx";
import Panel from "../components/Panel.jsx";
import QuestionEvaluationView from "../components/QuestionEvaluationView.jsx";
import StructuredDataView from "../components/StructuredDataView.jsx";
import { useEvaluationMapping } from "../hooks/useEvaluationMapping.js";
import { useEvaluationProcessing } from "../hooks/useEvaluationProcessing.js";
import { useOcrProcessing } from "../hooks/useOcrProcessing.js";
import { readJsonFile } from "../utils/jsonFile.js";
import { getAnswers } from "../utils/ocr.js";

const STEPS = [
  { id: "ocr", label: "OCR", title: "Answer Sheet" },
  { id: "assignment", label: "Assignment", title: "Assignment and Key" },
  { id: "mapping", label: "Mapping", title: "Question Mapping" },
  { id: "evaluation", label: "Evaluation", title: "Question-wise Results" },
];

function flattenAssessmentQuestions(assignment) {
  if (!assignment || typeof assignment !== "object") return [];
  const assessment = assignment.assessment || assignment;
  const sections = [
    assessment.mcq,
    assessment.shortAnswer,
    assessment.longAnswer,
    assessment.veryShortAnswer,
    assessment.answerKey,
    assessment.answer_key,
    assessment.questions,
    assignment.questions,
  ];
  for (const section of sections) {
    if (Array.isArray(section) && section.length) {
      return section;
    }
  }
  return [];
}

function formatAssessmentQuestions(assignment) {
  if (!assignment || typeof assignment !== "object") return [];
  const all = flattenAssessmentQuestions(assignment);
  if (Array.isArray(assignment.questions) && assignment.questions.length) {
    return assignment.questions;
  }
  return all;
}

function formatDisplayValue(value, fallback = "Not available") {
  if (value === null || value === undefined || value === "") return fallback;
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") return String(value);
  if (Array.isArray(value)) return value.map((item) => formatDisplayValue(item, "")).filter(Boolean).join(", ");
  try {
    return JSON.stringify(value);
  } catch {
    return fallback;
  }
}

export default function AnswerEvaluationWorkspace() {
  const [activeStep, setActiveStep] = useState("ocr");
  const [answerSheetFile, setAnswerSheetFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [zoom, setZoom] = useState(1);
  const [page, setPage] = useState(1);
  const [assignment, setAssignment] = useState(null);
  const [answerKey, setAnswerKey] = useState(null);
  const [assignmentName, setAssignmentName] = useState("");
  const [answerKeyName, setAnswerKeyName] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [activeQuestionIndex, setActiveQuestionIndex] = useState(0);

  const ocr = useOcrProcessing();
  const mapping = useEvaluationMapping();
  const evaluation = useEvaluationProcessing();

  const ocrResult = ocr.result?.assignment || ocr.result?.json_output || ocr.result || null;
  const answers = useMemo(() => getAnswers(ocr.result), [ocr.result]);
  const pageCount = ocr.result?.metadata?.pages || ocr.result?.pages?.length || 1;
  const mappedItems = mapping.result?.evaluation_items || [];
  const evaluatedItems = evaluation.result?.results || [];
  const questionCount = Math.max(mappedItems.length, evaluatedItems.length);
  const selectedMapping = mappedItems[activeQuestionIndex] || null;
  const selectedEvaluation = evaluatedItems[activeQuestionIndex] || null;
  const workflowReady = Boolean(answerSheetFile && assignment && answerKey && ocrResult);
  const currentStepIndex = STEPS.findIndex((step) => step.id === activeStep);

  const noticeValue = uploadError || ocr.error || mapping.error || evaluation.error || mapping.successMessage;
  const noticeIsError = Boolean(uploadError || ocr.error || mapping.error || evaluation.error);

  function goToStep(stepId) {
    setUploadError("");
    setActiveStep(stepId);
  }

  function goNext() {
    const next = STEPS[Math.min(currentStepIndex + 1, STEPS.length - 1)];
    goToStep(next.id);
  }

  function goPrevious() {
    const previous = STEPS[Math.max(currentStepIndex - 1, 0)];
    goToStep(previous.id);
  }

  function handleAnswerSheetSelect(file) {
    if (!file) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setAnswerSheetFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setZoom(1);
    setPage(1);
    setUploadError("");
    ocr.processFile(file);
  }

  async function handleJsonUpload(file, kind) {
    if (!file) return;
    setUploadError("");
    try {
      const parsed = await readJsonFile(file);
      if (kind === "assignment") {
        setAssignment(parsed);
        setAssignmentName(file.name);
      } else {
        setAnswerKey(parsed);
        setAnswerKeyName(file.name);
      }
    } catch (error) {
      setUploadError(error.message || "Invalid JSON file.");
    }
  }

  async function handlePrepareMapping() {
    if (!workflowReady) {
      setUploadError("Upload the answer sheet, assignment JSON, and answer key JSON before mapping.");
      return;
    }
    const mapped = await mapping.processMapping({ assignment, answerKey, studentOcr: ocrResult });
    setActiveQuestionIndex(0);
    if (mapped) goToStep("mapping");
  }

  async function handleRunEvaluation() {
    if (!ocrResult) {
      setUploadError("Complete OCR upload before evaluation.");
      return;
    }
    const result = await evaluation.processEvaluation({ assignment, studentOcr: ocrResult });
    setActiveQuestionIndex(0);
    if (result) goToStep("evaluation");
  }

  function renderStepPage() {
    if (activeStep === "assignment") {
      return (
        <section className="step-page assignment-page">
          <Panel title="Assignment and Answer Key" subtitle="Upload the question paper JSON and answer key or rubric JSON.">
            <div className="upload-two-up">
              <label className="json-dropzone">
                <input type="file" accept="application/json,.json" onChange={(event) => handleJsonUpload(event.target.files?.[0] || null, "assignment")} />
                <Layers3 size={22} />
                <strong>Assignment JSON</strong>
                <span>{assignmentName || "Not uploaded"}</span>
              </label>
              <label className="json-dropzone">
                <input type="file" accept="application/json,.json" onChange={(event) => handleJsonUpload(event.target.files?.[0] || null, "answerKey")} />
                <Sparkles size={22} />
                <strong>Answer Key JSON</strong>
                <span>{answerKeyName || "Not uploaded"}</span>
              </label>
            </div>
            <div className="assignment-summary wide-summary">
              <div>
                <span>Assignment</span>
                <strong>{formatDisplayValue(assignment?.title || assignment?.assessment?.assessmentMeta?.title || assignment?.assignment_id, "Not loaded")}</strong>
              </div>
              <div>
                <span>Subject</span>
                <strong>{formatDisplayValue(assignment?.subject || assignment?.class || assignment?.assessment?.assessmentMeta?.paperObjective, "Not loaded")}</strong>
              </div>
              <div>
                <span>Questions</span>
                <strong>{formatAssessmentQuestions(assignment).length}</strong>
              </div>
            </div>
          </Panel>
          <Panel title="Loaded Questions" subtitle="Questions detected in the assignment JSON.">
            <div className="question-list">
              {formatAssessmentQuestions(assignment).map((question, index) => (
                <div className="question-row" key={`${question.question_id || question.id || index}-${question.questionNumber || index}`}>
                  <strong>{question.question_id || question.id || question.questionNumber || `Q${index + 1}`}</strong>
                  <span>{formatDisplayValue(question.question || question.question_text || question.text, "No question text")}</span>
                </div>
              ))}
              {!formatAssessmentQuestions(assignment).length ? <div className="empty-compact">No assignment questions loaded.</div> : null}
            </div>
          </Panel>
        </section>
      );
    }

    if (activeStep === "mapping") {
      return (
        <section className="step-page mapping-page">
          <Panel
            title="Question Mapping"
            subtitle="Map extracted answers to question ids from the assignment JSON."
            action={
              <button className="button primary" onClick={handlePrepareMapping} disabled={!workflowReady || mapping.isProcessing}>
                <ListChecks size={16} />
                {mapping.isProcessing ? "Mapping..." : "Prepare Mapping"}
              </button>
            }
          >
            {mapping.result ? (
              <div className="mapping-list">
                {mappedItems.map((item, index) => (
                  <article className="mapping-card" key={`${item.question_id || index}-${item.mapping_status}`}>
                    <div className="answer-card-header">
                      <h3>{formatDisplayValue(item.question_id, `Q${index + 1}`)}</h3>
                      <span className={`status-pill ${item.mapping_status || ""}`}>
                        {formatDisplayValue(item.mapping_status, "unknown")}
                      </span>
                    </div>
                    <section>
                      <span>Question</span>
                      <p>{formatDisplayValue(item.question, "No matching assignment question.")}</p>
                    </section>
                    <section>
                      <span>Student Answer</span>
                      <p>{formatDisplayValue(item.student_answer, "No student answer found.")}</p>
                    </section>
                    <section>
                      <span>Answer Key</span>
                      <p>{formatDisplayValue(item.answer_key, "No answer key found.")}</p>
                    </section>
                  </article>
                ))}
              </div>
            ) : (
              <div className="empty-state">
                <ListChecks size={34} />
                <h3>No mapping yet</h3>
                <p>Prepare mapping after OCR, assignment, and answer key are loaded.</p>
              </div>
            )}
          </Panel>
        </section>
      );
    }

    if (activeStep === "evaluation") {
      return (
        <section className="step-page evaluation-page">
          <Panel
            title="Question-wise Evaluation"
            subtitle="Review marks, rubric matches, missing points, and feedback."
            action={
              <button className="button primary" onClick={handleRunEvaluation} disabled={!ocrResult || evaluation.isProcessing}>
                <PlayCircle size={15} />
                {evaluation.isProcessing ? "Evaluating..." : "Run Evaluation"}
              </button>
            }
          >
            <div className="mapping-and-evaluation">
              <div className="mapping-toolbar">
                <button className="button" onClick={() => setActiveQuestionIndex((value) => Math.max(value - 1, 0))} disabled={activeQuestionIndex === 0}>
                  <ArrowLeft size={15} />
                  Previous
                </button>
                <span>{activeQuestionIndex + 1} / {questionCount || 0}</span>
                <button className="button" onClick={() => setActiveQuestionIndex((value) => Math.min(value + 1, questionCount - 1))} disabled={activeQuestionIndex >= questionCount - 1}>
                  Next
                  <ArrowRight size={15} />
                </button>
              </div>
              <QuestionEvaluationView evaluationItem={selectedEvaluation || selectedMapping} isProcessing={evaluation.isProcessing} />
            </div>
          </Panel>
          <FinalEvaluationPanel evaluation={evaluation.result || null} isProcessing={evaluation.isProcessing} error={evaluation.error} onReevaluate={handleRunEvaluation} />
        </section>
      );
    }

    return (
      <section className="step-page ocr-page">
        <Panel title="Answer Sheet Upload" subtitle="Upload and inspect the student answer sheet.">
          <div className="upload-stage">
            <label className="upload-dropzone">
              <input type="file" accept="image/*,.pdf" onChange={(event) => handleAnswerSheetSelect(event.target.files?.[0] || null)} />
              <FileUp size={28} />
              <strong>Drop or choose the answer sheet</strong>
              <span>PNG, JPG, PDF supported</span>
            </label>
            <div className="mini-metrics">
              <div>
                <span>Status</span>
                <strong>{ocr.isProcessing ? "Extracting OCR" : ocr.result ? "OCR complete" : "Waiting for upload"}</strong>
              </div>
              <div>
                <span>Pages</span>
                <strong>{pageCount}</strong>
              </div>
              <div>
                <span>File</span>
                <strong>{answerSheetFile?.name || "None"}</strong>
              </div>
            </div>
          </div>
          <DocumentViewer
            file={answerSheetFile}
            previewUrl={previewUrl}
            zoom={zoom}
            page={page}
            pageCount={pageCount}
            onZoomIn={() => setZoom((value) => Math.min(value + 0.15, 2.4))}
            onZoomOut={() => setZoom((value) => Math.max(value - 0.15, 0.55))}
            onPrevPage={() => setPage((value) => Math.max(value - 1, 1))}
            onNextPage={() => setPage((value) => Math.min(value + 1, pageCount))}
            onFileSelect={handleAnswerSheetSelect}
          />
        </Panel>
        <OcrExtractionView answers={answers} result={ocr.result} isProcessing={ocr.isProcessing} error={ocr.error} />
        <StructuredDataView answers={answers} result={ocr.result ? { assignment: ocrResult, json_output: ocr.result } : null} />
      </section>
    );
  }

  return (
    <main className="workspace grading-workspace">
      <header className="workspace-header step-header">
        <div>
          <p className="app-kicker">Deep graded answer paper</p>
          <h1>{STEPS[currentStepIndex]?.title || "Grading Workspace"}</h1>
        </div>
        <nav className="step-tabs" aria-label="Workflow steps">
          {STEPS.map((step, index) => (
            <button
              key={step.id}
              className={activeStep === step.id ? "active" : ""}
              onClick={() => goToStep(step.id)}
              type="button"
            >
              <span>{index + 1}</span>
              {step.label}
            </button>
          ))}
        </nav>
      </header>

      {noticeValue ? (
        <div className={`notice ${noticeIsError ? "error" : "success"}`}>
          {noticeIsError ? <AlertCircle size={17} /> : <CheckCircle2 size={17} />}
          <span>{formatDisplayValue(noticeValue, "Unknown message")}</span>
        </div>
      ) : null}

      {renderStepPage()}

      <footer className="step-footer">
        <button className="button" onClick={goPrevious} disabled={currentStepIndex === 0}>
          <ArrowLeft size={15} />
          Back
        </button>
        {activeStep === "assignment" ? (
          <button
            className="button primary"
            onClick={handlePrepareMapping}
            disabled={!answerSheetFile || !assignment || mapping.isProcessing}
          >
            <ListChecks size={15} />
            {mapping.isProcessing ? "Mapping..." : "Prepare Mapping"}
          </button>
        ) : activeStep === "mapping" ? (
              <button className="button primary" onClick={handleRunEvaluation} disabled={!ocrResult || evaluation.isProcessing}>
                <PlayCircle size={15} />
                {evaluation.isProcessing ? "Evaluating..." : "Run Evaluation"}
              </button>
        ) : (
          <button className="button primary" onClick={goNext} disabled={currentStepIndex === STEPS.length - 1}>
            Next
            <ArrowRight size={15} />
          </button>
        )}
      </footer>
    </main>
  );
}
