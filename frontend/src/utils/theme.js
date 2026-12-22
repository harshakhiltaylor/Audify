// utils/theme.js
export const C = {
  bg:       "#0A0C10",
  surface:  "#111318",
  card:     "#161B24",
  border:   "#1E2733",
  accent:   "#00D4FF",
  accent2:  "#7B61FF",
  green:    "#00E5A0",
  red:      "#FF4D6A",
  yellow:   "#FFD166",
  text:     "#E8EDF5",
  muted:    "#5A6478",
  gradient: "linear-gradient(135deg,#00D4FF 0%,#7B61FF 100%)",
};

export const b64toWavUrl = b64 => `data:audio/wav;base64,${b64}`;
export const b64toPngUrl = b64 => `data:image/png;base64,${b64}`;
