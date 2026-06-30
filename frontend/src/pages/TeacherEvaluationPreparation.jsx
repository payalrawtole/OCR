import { AlertCircle, CheckCircle2, ClipboardList, Loader2 } from "lucide-react";
import { useMemo, useState } from "react";
import JsonUploadBox from "../components/JsonUploadBox.jsx";
import Panel from "../components/Panel.jsx";
import DocumentViewer from "../components/DocumentViewer.jsx";
import OcrExtractionView from "../components/OcrExtractionView.jsx";
import StructuredDataView from "../components/StructuredDataView.jsx";
import { useEvaluationMapping } from "../hooks/useEvaluationMapping.js";
import { useOcrProcessing } from "../hooks/useOcrProcessing.js";
import { readJsonFile } from "../utils/jsonFile.js";
import { getAnswers } from "../utils/ocr.js";

function formatDisplayValue(value, fallback = "Not available") {
  if (value === null || value === undefined || value === "") return fallback;
  if (typeof value === "string" || typeof value === "number" || typeof value === "boolean") return String(value);
  try {
    return JSON.stringify(value);
  } catch {
    return fallback;
  }
}

export default function TeacherEvaluationPreparation() {
  const [assignment, setAssignment] = useState(null);
  const [answerKey, setAnswerKey] = useState(null);
  const [assignmentFileName, setAssignmentFileName] = useState("");
  const [answerKeyFileName, setAnswerKeyFileName] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [zoom, setZoom] = useState(1);
  const [page, setPage] = useState(1);
  const ocr = useOcrProcessing();
  const mapping = useEvaluationMapping();
  const answers = useMemo(() => getAnswers(ocr.result), [ocr.result]);
  const pageCount = ocr.result?.metadata?.pages || ocr.result?.pages?.length || 1;
  const selectedItem = mapping.result?.evaluation_items?.[0] || null;

  async function handleJsonUpload(file, type) {
    if (!file) return;
    setUploadError("");
    try {
      const parsed = await readJsonFile(file);
      if (type === "assignment") {
        setAssignment(parsed);
        setAssignmentFileName(file.name);
      } else {
        setAnswerKey(parsed);
        setAnswerKeyFileName(file.name);
      }
    } catch (err) {
      setUploadError(err.message);
    }
  }

  function handleFileSelect(nextFile) {
    if (!nextFile) return;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(nextFile);
    setPreviewUrl(URL.createObjectURL(nextFile));
    setZoom(1);
    setPage(1);
    ocr.processFile(nextFile);
  }

  function processMapping() {
    if (!assignment || !answerKey || !ocr.result) {
      setUploadError("Upload assignment JSON, answer key JSON, and process a student answer sheet first.");
      return;
    }
    mapping.processMapping({ assignment, answerKey, studentOcr: ocr.result.assignment || ocr.result.json_output || ocr.result });
  }

  return (
    <main className="workspace">
      <header className="workspace-header">
        <div>
          <p className="app-kicker">Teacher Evaluation Preparation</p>
          <h1>Assignment Question + Answer Key Mapping</h1>
        </div>
        <button
          className="primary-action"
          onClick={processMapping}
          disabled={mapping.isProcessing || ocr.isProcessing}
        >
          {mapping.isProcessing ? <Loader2 size={17} className="spin-icon" /> : <ClipboardList size={17} />}
          Process Mapping
        </button>
      </header>

      {(uploadError || mapping.error || ocr.error || mapping.successMessage) ? (
        <div className={`notice ${mapping.successMessage ? "success" : "error"}`}>
          {mapping.successMessage ? <CheckCircle2 size={17} /> : <AlertCircle size={17} />}
          <span>{formatDisplayValue(mapping.successMessage || uploadError || mapping.error || ocr.error, "Unknown error")}</span>
        </div>
      ) : null}

      <section className="workspace-grid teacher-grid">
        <Panel
          title="Assignment Details"
          subtitle="Load questions and answer keys for the selected assignment."
          className="assignment-panel"
        >
          <div className="prep-controls">
            <JsonUploadBox
              label="Upload assignment"
              description="Assignment questions JSON"
              fileName={assignmentFileName}
              onUpload={(file) => handleJsonUpload(file, "assignment")}
            />
            <JsonUploadBox
              label="Upload answer key"
              description="Official answer key JSON"
              fileName={answerKeyFileName}
              onUpload={(file) => handleJsonUpload(file, "answerKey")}
            />
          </div>

          <div className="assignment-summary">
            <div>
              <span>Assignment name</span>
              <strong>{assignment?.title || "Not loaded"}</strong>
            </div>
            <div>
              <span>Subject</span>
              <strong>{assignment?.subject || "Not loaded"}</strong>
            </div>
            <div>
              <span>Total questions</span>
              <strong>{assignment?.questions?.length || 0}</strong>
            </div>
          </div>

          <div className="question-list">
            {(assignment?.questions || []).map((question, index) => (
              <div className="question-row" key={`${question.question_id}-${index}`}>
                <strong>{question.question_id || `Q${index + 1}`}</strong>
                <span>{formatDisplayValue(question.question_text || question.question || question.text, "No question text")}</span>
              </div>
            ))}
            {!assignment?.questions?.length ? (
              <div className="empty-compact">No assignment questions loaded.</div>
            ) : null}
          </div>

          <DocumentViewer
            file={file}
            previewUrl={previewUrl}
            zoom={zoom}
            page={page}
            pageCount={pageCount}
            onZoomIn={() => setZoom((value) => Math.min(value + 0.15, 2.4))}
            onZoomOut={() => setZoom((value) => Math.max(value - 0.15, 0.55))}
            onPrevPage={() => setPage((value) => Math.max(value - 1, 1))}
            onNextPage={() => setPage((value) => Math.min(value + 1, pageCount))}
            onFileSelect={handleFileSelect}
          />
        </Panel>

        <Panel
          title="Question Mapping View"
          subtitle="Prepared question, answer key, and student response mapping."
          className="mapping-panel"
        >
          {mapping.result ? (
            <div className="mapping-list">
              {mapping.result.evaluation_items.map((item) => (
                <article className="mapping-card" key={`${item.question_id}-${item.mapping_status}`}>
                  <div className="answer-card-header">
                    <h3>{item.question_id}</h3>
                    <span className={`status-pill ${item.mapping_status}`}>{formatDisplayValue(item.mapping_status, "unknown")}</span>
                  </div>
                  <section>
                    <span>Question</span>
                    <p>{formatDisplayValue(item.question, "No matching assignment question.")}</p>
                  </section>
                  <section>
                    <span>Answer Key</span>
                    <p>{formatDisplayValue(item.answer_key, "No answer key found.")}</p>
                  </section>
                  <section>
                    <span>Student Answer</span>
                    <p>{formatDisplayValue(item.student_answer, "No student answer found.")}</p>
                  </section>
                </article>
              ))}
            </div>
          ) : ocr.result ? (
            <OcrExtractionView answers={answers} result={ocr.result} isProcessing={ocr.isProcessing} error={ocr.error} />
          ) : (
            <div className="empty-state">
              <ClipboardList size={34} />
              <h3>Mapping not prepared</h3>
              <p>Upload the required files and process mapping to preview evaluation items.</p>
            </div>
          )}
        </Panel>

        <StructuredDataView
          answers={[]}
          result={mapping.result ? { assignment: mapping.result, json_output: mapping.result } : null}
        />
      </section>
    </main>
  );
}
