// components/FileUploadPanel.jsx
import { useRef, useState } from "react";
import { C } from "../utils/theme";

function FilePicker({ label, inputRef, accept }) {
  const [fileName, setFileName] = useState("");
  return (
    <div style={{ marginBottom: 14 }}>
      <div style={{
        color: C.muted, fontSize: 11, letterSpacing: 0.8,
        textTransform: "uppercase", marginBottom: 6,
      }}>{label}</div>
      <input
        ref={inputRef} type="file" accept={accept}
        onChange={e => setFileName(e.target.files?.[0]?.name || "")}
        style={{ display: "none" }} id={`file-${label}`}
      />
      <label htmlFor={`file-${label}`} style={{
        display: "flex", alignItems: "center", gap: 10,
        background: C.surface, border: `1px dashed ${C.border}`,
        borderRadius: 10, padding: "13px 16px", cursor: "pointer",
        color: C.muted, fontSize: 13, transition: "border-color 0.2s",
      }}>
        <span style={{ fontSize: 18 }}>📂</span>
        <span>{fileName || "Click to select an audio file"}</span>
      </label>
    </div>
  );
}

export default function FileUploadPanel({ onEnhance, loading }) {
  const noisyRef = useRef(null);
  const cleanRef = useRef(null);

  return (
    <div style={{
      background: C.card, border: `1px solid ${C.border}`,
      borderRadius: 16, padding: 24,
    }}>
      <FilePicker label="Noisy Audio *"
                  inputRef={noisyRef} accept=".wav,audio/*" />
      <FilePicker label="Clean Reference (optional — enables metrics)"
                  inputRef={cleanRef} accept=".wav,audio/*" />

      <button
        onClick={() => onEnhance(noisyRef.current?.files?.[0],
                                  cleanRef.current?.files?.[0])}
        disabled={loading}
        style={{
          width: "100%", padding: "14px 0", border: "none",
          borderRadius: 10,
          cursor: loading ? "not-allowed" : "pointer",
          background: loading ? C.border : C.gradient,
          color: "#fff", fontWeight: 700, fontSize: 15,
          letterSpacing: 0.4, opacity: loading ? 0.65 : 1,
          transition: "all 0.2s",
        }}
      >
        {loading ? "⏳  Enhancing ..." : "⚡  Enhance Speech"}
      </button>
    </div>
  );
}
