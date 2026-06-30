import { Check, Clipboard, Database } from "lucide-react";
import { useMemo, useState } from "react";
import Panel from "./Panel.jsx";
import { formatConfidence } from "../utils/ocr.js";

export default function StructuredDataView({ answers, result }) {
  const [copied, setCopied] = useState(false);
  const selectedAnswer = answers[0] || null;
  const processedObject = result?.json_output || result?.assignment || null;
  const jsonText = useMemo(
    () => JSON.stringify(processedObject || result || {}, null, 2),
    [processedObject, result],
  );

  async function copyJson() {
    if (!jsonText || jsonText === "{}") return;
    await navigator.clipboard.writeText(jsonText);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1400);
  }

  return (
    <Panel
      title="Structured Data View"
      subtitle="Processed answer object returned by the OCR backend."
      action={
        <button className="copy-button" onClick={copyJson} disabled={!result} title="Copy JSON">
          {copied ? <Check size={16} /> : <Clipboard size={16} />}
          {copied ? "Copied" : "Copy JSON"}
        </button>
      }
      className="data-panel"
    >
      {result ? (
        <>
          <div className="object-summary">
            <div>
              <span>Question</span>
              <strong>{selectedAnswer?.questionId || "Not detected"}</strong>
            </div>
            <div>
              <span>Status</span>
              <strong>{selectedAnswer?.status || "Processed"}</strong>
            </div>
            <div>
              <span>Confidence</span>
              <strong>{formatConfidence(selectedAnswer?.confidence)}</strong>
            </div>
          </div>

          <div className="processed-answer">
            <span>Answer</span>
            <p>{selectedAnswer?.answer || "No structured answer text detected."}</p>
          </div>

          <div className="json-viewer">
            <div className="json-title">JSON viewer</div>
            <pre>{jsonText}</pre>
          </div>
        </>
      ) : (
        <div className="empty-state">
          <Database size={34} />
          <h3>No processed object yet</h3>
          <p>The backend JSON response will appear after OCR finishes.</p>
        </div>
      )}
    </Panel>
  );
}
