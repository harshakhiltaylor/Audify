// components/AudioPlayer.jsx
import { C, b64toWavUrl } from "../utils/theme";

export default function AudioPlayer({ b64, label, color = C.accent }) {
  if (!b64) return null;
  return (
    <div style={{ marginBottom: 14 }}>
      {label && (
        <div style={{
          color, fontSize: 11, fontWeight: 700, letterSpacing: 0.8,
          textTransform: "uppercase", marginBottom: 6,
        }}>{label}</div>
      )}
      <audio
        controls
        src={b64toWavUrl(b64)}
        style={{ width: "100%", height: 38, accentColor: color }}
      />
    </div>
  );
}
