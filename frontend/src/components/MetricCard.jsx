// components/MetricCard.jsx
import { C } from "../utils/theme";

export default function MetricCard({ label, noisy, enhanced }) {
  const improved = enhanced > noisy;
  const diff     = Math.abs(enhanced - noisy).toFixed(3);

  return (
    <div style={{
      background: C.surface, border: `1px solid ${C.border}`,
      borderRadius: 12, padding: "14px 18px", minWidth: 140, flex: 1,
    }}>
      <div style={{
        color: C.muted, fontSize: 10, letterSpacing: 1.2,
        textTransform: "uppercase", marginBottom: 10,
      }}>{label}</div>

      <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
        <span style={{ color: C.muted, fontSize: 13 }}>
          {noisy?.toFixed(3)}
        </span>
        <span style={{ color: C.muted, fontSize: 12 }}>→</span>
        <span style={{
          fontSize: 22, fontWeight: 800,
          color: improved ? C.green : C.red,
        }}>{enhanced?.toFixed(3)}</span>
      </div>

      <div style={{
        marginTop: 8,
        display: "flex", alignItems: "center", gap: 4,
        fontSize: 11, color: improved ? C.green : C.red,
      }}>
        <span>{improved ? "▲" : "▼"}</span>
        <span>{diff}</span>
        <span style={{ color: C.muted, marginLeft: 4 }}>
          {improved ? "improved" : "degraded"}
        </span>
      </div>
    </div>
  );
}
