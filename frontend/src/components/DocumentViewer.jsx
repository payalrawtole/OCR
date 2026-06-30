import { ChevronLeft, ChevronRight, FileUp, Image as ImageIcon, ZoomIn, ZoomOut } from "lucide-react";
import Panel from "./Panel.jsx";

export default function DocumentViewer({
  file,
  previewUrl,
  zoom,
  onZoomIn,
  onZoomOut,
  onFileSelect,
  page,
  pageCount,
  onPrevPage,
  onNextPage,
}) {
  const isPdf = file?.type === "application/pdf" || file?.name?.toLowerCase().endsWith(".pdf");

  return (
    <Panel
      title="Answer Sheet Viewer"
      subtitle="Upload and inspect the original answer sheet."
      action={
        <label className="icon-button upload-button" title="Upload PDF or image">
          <FileUp size={18} />
          <input
            type="file"
            accept="image/*,application/pdf,.pdf"
            onChange={(event) => onFileSelect(event.target.files?.[0] || null)}
          />
        </label>
      }
      className="viewer-panel"
    >
      <div className="viewer-toolbar">
        <button className="icon-button" onClick={onZoomOut} title="Zoom out" disabled={!previewUrl}>
          <ZoomOut size={17} />
        </button>
        <span className="toolbar-value">{Math.round(zoom * 100)}%</span>
        <button className="icon-button" onClick={onZoomIn} title="Zoom in" disabled={!previewUrl}>
          <ZoomIn size={17} />
        </button>
        <div className="toolbar-spacer" />
        <button className="icon-button" onClick={onPrevPage} title="Previous page" disabled={!previewUrl || page <= 1}>
          <ChevronLeft size={17} />
        </button>
        <span className="toolbar-value">Page {page} / {pageCount || 1}</span>
        <button className="icon-button" onClick={onNextPage} title="Next page" disabled={!previewUrl || page >= (pageCount || 1)}>
          <ChevronRight size={17} />
        </button>
      </div>

      <div className="document-canvas">
        {!previewUrl ? (
          <div className="empty-state">
            <ImageIcon size={34} />
            <h3>No answer sheet selected</h3>
            <p>Upload a PDF or image to begin OCR extraction.</p>
          </div>
        ) : isPdf ? (
          <iframe
            title="Uploaded PDF answer sheet"
            src={`${previewUrl}#page=${page}&zoom=${Math.round(zoom * 100)}`}
            className="pdf-frame"
          />
        ) : (
          <img
            src={previewUrl}
            alt="Uploaded answer sheet"
            style={{ transform: `scale(${zoom})` }}
          />
        )}
      </div>

      {file ? (
        <div className="file-meta">
          <span>{file.name}</span>
          <span>{(file.size / 1024 / 1024).toFixed(2)} MB</span>
        </div>
      ) : null}
    </Panel>
  );
}
