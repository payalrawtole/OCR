import { FileText } from "lucide-react";
import Panel from "./Panel.jsx";
import { formatConfidence, getPageLabel, getRawAnswers, getAnswers } from "../utils/ocr.js";

export default function OcrExtractionView({ answers, result, isProcessing, error }) {
  const fallbackRaw = (result?.pages?.[0]?.text || result?.pages?.[0]?.markdown || result?.text || result?.markdown || "");
  const displayAnswers = answers.length ? answers : (getRawAnswers(result) || []);
  const hasRawFallback = Boolean(fallbackRaw);
  const hasResult = Boolean(result);
  const showEmpty = !isProcessing && !error && !displayAnswers.length && !hasRawFallback;

  const allRegions = (result?.pages || []).flatMap(page =>
    (page.regions || []).map(r => ({ ...r, page: page.page }))
  ).sort((a, b) => (a.page || 1) - (b.page || 1) || (a.reading_order || 0) - (b.reading_order || 0));

  function renderAnswerCard(item, idx) {
    const qNumber = item.questionNumber || "Raw";
    const qId = item.questionId || `Page ${item.page ?? 1}`;
    const text = item.answer || "No answer text extracted.";
    return (
      <article className="answer-card" key={`${qId}-${idx}`}>
        <div className="answer-card-header">
          <div>
            <span className="eyebrow">Question {qNumber}</span>
            <h3>{qId}</h3>
          </div>
          <span className="status-pill">{item.status}</span>
        </div>
        <p className="answer-label">Extracted Answer</p>
        <p className="answer-text">{text}</p>
        <div className="answer-meta">
          <span>OCR confidence: {formatConfidence(item.confidence)}</span>
          <span>{getPageLabel(item, result)}</span>
        </div>
      </article>
    );
  }

  function renderDiagramGallery() {
    if (!allRegions.length) return null;
    return (
      <div className="diagram-gallery">
        <h3>Extracted Diagrams & Figures</h3>
        {allRegions.map((reg, ri) => (
          <div key={`dg-${ri}`} className="diagram-gallery-item">
            <span className="diagram-label">Page {reg.page} — Diagram</span>
            <img src={`data:image/png;base64,${reg.cropped_image}`} alt={`Page ${reg.page} diagram`} />
          </div>
        ))}
      </div>
    );
  }

  return (
    <Panel
      title="OCR Extraction View"
      subtitle="Question-answer text extracted by the backend OCR pipeline."
      className="extraction-panel"
    >
      {isProcessing ? (
        <div className="processing-state">
          <div className="spinner" />
          <h3>Processing answer sheet</h3>
          <p>Running OCR extraction and question-answer parsing.</p>
        </div>
      ) : error ? (
        <div className="error-state">
          <h3>OCR processing failed</h3>
          <p>{error}</p>
        </div>
      ) : displayAnswers.length ? (
        <div className="answer-list">
          {displayAnswers.map((item, index) => renderAnswerCard(item, index))}
        </div>
      ) : hasRawFallback ? (
        <div className="answer-list">
          {renderAnswerCard({ questionNumber: "", questionId: "Raw OCR", answer: fallbackRaw, confidence: null, page: result?.pages?.[0]?.page ?? null, status: "Processed" }, 0)}
        </div>
      ) : showEmpty && hasResult ? (
        <div className="empty-state">
          <FileText size={34} />
          <h3>No structured answers found</h3>
          <p>The OCR response is available in the structured data panel.</p>
        </div>
      ) : (
        <div className="empty-state">
          <FileText size={34} />
          <h3>Waiting for OCR output</h3>
          <p>Upload an answer sheet to view extracted answers.</p>
        </div>
      )}
      {renderDiagramGallery()}
    </Panel>
  );
}
