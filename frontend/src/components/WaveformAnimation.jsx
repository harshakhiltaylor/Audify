// components/WaveformAnimation.jsx
import { C } from "../utils/theme";

export default function WaveformAnimation({ active, color = C.accent, bars = 14 }) {
  return (
    <div style={{
      display: "flex", alignItems: "center",
      justifyContent: "center", gap: 4, height: 48,
    }}>
      {[...Array(bars)].map((_, i) => (
        <div
          key={i}
          style={{
            width: 3,
            borderRadius: 3,
            background: active ? color : C.border,
            height: active ? "60%" : "20%",
            animation: active
              ? `waveBar 0.8s ease-in-out ${i * 0.06}s infinite alternate`
              : "none",
            transition: "background 0.3s, height 0.3s",
          }}
        />
      ))}
      <style>{`
        @keyframes waveBar {
          from { height: 15%; }
          to   { height: 85%; }
        }
      `}</style>
    </div>
  );
}
