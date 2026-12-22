// components/ModelResultPanel.jsx
import { C } from "../utils/theme";
import AudioPlayer    from "./AudioPlayer";
import SpectrogramView from "./SpectrogramView";
import MetricCard     from "./MetricCard";

export default function ModelResultPanel({ data, label, color, archLabel }) {
  if (!data) return null;
  const m = data.metrics;

  return (
    <div style={{
      background: C.card,
      border: `1px solid ${color}44`,
      borderRadius: 16, padding: 22, marginBottom: 18,
    }}>
      {/* Header */}
      <div style={{ marginBottom: 16 }}>
        <div style={{
          fontSize: 15, fontWeight: 800, color,
          letterSpacing: 0.3,
        }}>{label}</div>
        {archLabel && (
          <div style={{
            fontSize: 11, color: C.muted, marginTop: 3,
            letterSpacing: 0.5,
          }}>{archLabel}</div>
        )}
      </div>

      {/* Audio */}
      <AudioPlayer
        b64={data.audio_b64}
        label="Enhanced Audio"
        color={color}
      />

      {/* Metrics */}
      {m && (
        <div style={{
          display: "flex", flexWrap: "wrap", gap: 10, marginTop: 16,
        }}>
          <MetricCard
            label="PESQ (WB)"
            noisy={m.pesq_noisy}
            enhanced={m.pesq_enhanced}
          />
          <MetricCard
            label="STOI"
            noisy={m.stoi_noisy}
            enhanced={m.stoi_enhanced}
          />
          <MetricCard
            label="Seg-SNR dB"
            noisy={m.segsnr_noisy}
            enhanced={m.segsnr_enhanced}
          />
        </div>
      )}

      {/* Spectrogram */}
      <SpectrogramView
        b64={data.comparison_b64 || data.spectrogram_b64}
        title={data.comparison_b64 ? "Noisy → Enhanced → Clean" : "Enhanced Spectrogram"}
      />
    </div>
  );
}
