// components/SpectrogramView.jsx
import { C, b64toPngUrl } from "../utils/theme";

export default function SpectrogramView({ b64, title }) {
  if (!b64) return null;
  return (
    <div style={{
      background: C.card, border: `1px solid ${C.border}`,
      borderRadius: 12, overflow: "hidden", marginTop: 14,
    }}>
      {title && (
        <div style={{
          padding: "8px 14px",
          borderBottom: `1px solid ${C.border}`,
          fontSize: 11, color: C.muted, letterSpacing: 0.6,
          textTransform: "uppercase",
        }}>{title}</div>
      )}
      <img
        src={b64toPngUrl(b64)}
        alt={title || "spectrogram"}
        style={{ width: "100%", display: "block" }}
      />
    </div>
  );
}
