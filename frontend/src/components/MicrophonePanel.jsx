// components/MicrophonePanel.jsx
import { C } from "../utils/theme";
import WaveformAnimation from "./WaveformAnimation";
import { useMicrophone } from "../hooks/useMicrophone";

export default function MicrophonePanel({ onEnhance, loading }) {
  const { recording, seconds, micError, start, stop } = useMicrophone();

  const handleStop = async () => {
    const b64 = await stop();
    if (b64) onEnhance(b64);
  };

  return (
    <div style={{
      background: C.card, border: `1px solid ${C.border}`,
      borderRadius: 16, padding: 28, textAlign: "center",
    }}>
      <WaveformAnimation active={recording} color={C.accent} />

      <div style={{
        color: C.muted, fontSize: 13, margin: "14px 0",
        minHeight: 20,
      }}>
        {recording
          ? `🔴  Recording ...  ${seconds}s`
          : "Click Start to record from your microphone"}
      </div>

      {micError && (
        <div style={{
          color: C.red, fontSize: 12, marginBottom: 12,
          background: `${C.red}18`, padding: "8px 12px", borderRadius: 8,
        }}>{micError}</div>
      )}

      <div style={{ display: "flex", gap: 12, justifyContent: "center" }}>
        <button
          onClick={start}
          disabled={recording || loading}
          style={{
            padding: "12px 30px", border: "none", borderRadius: 10,
            cursor: (recording || loading) ? "not-allowed" : "pointer",
            background: (recording || loading) ? C.border : C.green,
            color: "#000", fontWeight: 700, fontSize: 14,
            opacity: (recording || loading) ? 0.5 : 1,
          }}
        >▶  Start</button>

        <button
          onClick={handleStop}
          disabled={!recording || loading}
          style={{
            padding: "12px 30px", border: "none", borderRadius: 10,
            cursor: (!recording || loading) ? "not-allowed" : "pointer",
            background: (!recording || loading) ? C.border : C.red,
            color: "#fff", fontWeight: 700, fontSize: 14,
            opacity: (!recording || loading) ? 0.5 : 1,
          }}
        >■  Stop & Enhance</button>
      </div>
    </div>
  );
}
