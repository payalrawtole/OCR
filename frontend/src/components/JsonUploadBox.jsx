import { FileJson } from "lucide-react";

export default function JsonUploadBox({ label, description, fileName, onUpload }) {
  return (
    <label className="json-upload-box">
      <FileJson size={18} />
      <span>
        <strong>{label}</strong>
        <small>{fileName || description}</small>
      </span>
      <input
        type="file"
        accept="application/json,.json"
        onChange={(event) => onUpload(event.target.files?.[0] || null)}
      />
    </label>
  );
}
