// App.jsx — Main application component
import { useState }        from "react";
import { C }               from "./utils/theme";
import { useEnhancement }  from "./hooks/useEnhancement";
import FileUploadPanel     from "./components/FileUploadPanel";
import MicrophonePanel     from "./components/MicrophonePanel";
import AudioPlayer         from "./components/AudioPlayer";
import SpectrogramView     from "./components/SpectrogramView";
import ModelResultPanel    from "./components/ModelResultPanel";

// ── Small UI atoms ────────────────────────────────────────────────────────────
function TabButton({ id, label, active, onClick }) {
  return (
    <button onClick={() => onClick(id)} style={{
      flex: 1, padding: "12px 0", border: "none", cursor: "pointer",
      borderRadius: 10, fontWeight: 700, fontSize: 14,
      background: active ? C.gradient : "transparent",
      color: active ? "#fff" : C.muted,
      transition: "all 0.2s",
    }}>{label}</button>
  );
}

function ModelButton({ id, label, active, onClick }) {
  return (
    <button onClick={() => onClick(id)} style={{
      padding: "9px 20px",
      border: `1px solid ${active ? C.accent : C.border}`,
      borderRadius: 8, cursor: "pointer", fontSize: 13, fontWeight: 600,
      background: active ? `${C.accent}18` : "transparent",
      color: active ? C.accent : C.muted,
      transition: "all 0.2s",
    }}>{label}</button>
  );
}

function ErrorBanner({ message }) {
  if (!message) return null;
  return (
    <div style={{
      background: `${C.red}18`, border: `1px solid ${C.red}44`,
      borderRadius: 10, padding: "12px 16px", marginBottom: 20,
      color: C.red, fontSize: 13,
    }}>⚠  {message}</div>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────
export default function App() {
  const [tab,      setTab]      = useState("upload");
  const [model,    setModel]    = useState("both");
  const { loading, result, error, enhanceFile, enhanceMic, reset } = useEnhancement();

  const switchTab = id => { setTab(id); reset(); };

  const handleFileEnhance = (noisyFile, cleanFile) => {
    if (!noisyFile) return;
    enhanceFile(noisyFile, cleanFile, model);
  };

  const handleMicEnhance = b64 => {
    enhanceMic(b64, model);
  };

  return (
    <div style={{
      minHeight: "100vh",
      background: C.bg,
      color: C.text,
      fontFamily: "'DM Mono','JetBrains Mono','Fira Code',monospace",
      padding: "0 0 80px",
    }}>

      {/* ── Header ─────────────────────────────────────────────────────────── */}
      <header style={{
        padding: "36px 24px 28px",
        borderBottom: `1px solid ${C.border}`,
        background: `linear-gradient(180deg,${C.surface} 0%,${C.bg} 100%)`,
      }}>
        <div style={{ maxWidth: 860, margin: "0 auto" }}>
          <div style={{
            display: "inline-flex", alignItems: "center", gap: 8,
            background: `${C.accent}14`,
            border: `1px solid ${C.accent}33`,
            borderRadius: 6, padding: "5px 12px",
            fontSize: 10, color: C.accent, letterSpacing: 1.2,
            textTransform: "uppercase", marginBottom: 16,
          }}>
            <span style={{
              width: 6, height: 6, borderRadius: "50%",
              background: C.green,
              boxShadow: `0 0 6px ${C.green}`,
            }}/>
            DNN · BiLSTM+Attention · VoiceBank-DEMAND
          </div>

          <h1 style={{
            margin: 0, fontSize: 34, fontWeight: 800, letterSpacing: -0.5,
            background: C.gradient,
            WebkitBackgroundClip: "text",
            WebkitTextFillColor: "transparent",
          }}>Speech Enhancement</h1>

          <p style={{
            color: C.muted, marginTop: 10, fontSize: 14,
            maxWidth: 560, lineHeight: 1.6,
          }}>
            Upload a noisy .wav or record from your microphone.
            Choose a model to suppress background noise and reconstruct clean speech.
          </p>
        </div>
      </header>

      {/* ── Body ───────────────────────────────────────────────────────────── */}
      <main style={{ maxWidth: 860, margin: "32px auto", padding: "0 24px" }}>

        {/* Tab switcher */}
        <div style={{
          display: "flex", gap: 6,
          background: C.surface, border: `1px solid ${C.border}`,
          borderRadius: 14, padding: 6, marginBottom: 24,
        }}>
          <TabButton id="upload" label="📁  Upload File"
                     active={tab==="upload"} onClick={switchTab}/>
          <TabButton id="mic"    label="🎙  Live Microphone"
                     active={tab==="mic"}    onClick={switchTab}/>
        </div>

        {/* Model selector */}
        <div style={{ marginBottom: 24 }}>
          <div style={{
            color: C.muted, fontSize: 10, letterSpacing: 1.2,
            textTransform: "uppercase", marginBottom: 10,
          }}>Select Model</div>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
            <ModelButton id="dnn"  label="DNN"
                         active={model==="dnn"}  onClick={setModel}/>
            <ModelButton id="lstm" label="LSTM + Attention"
                         active={model==="lstm"} onClick={setModel}/>
            <ModelButton id="both" label="⚡ Compare Both"
                         active={model==="both"} onClick={setModel}/>
          </div>
        </div>

        {/* Input panels */}
        {tab === "upload" && (
          <div style={{ marginBottom: 28 }}>
            <FileUploadPanel onEnhance={handleFileEnhance} loading={loading}/>
          </div>
        )}
        {tab === "mic" && (
          <div style={{ marginBottom: 28 }}>
            <MicrophonePanel onEnhance={handleMicEnhance} loading={loading}/>
          </div>
        )}

        {/* Error */}
        <ErrorBanner message={error}/>

        {/* Results */}
        {result && (
          <section>
            {/* Noisy input */}
            <div style={{
              background: C.card, border: `1px solid ${C.border}`,
              borderRadius: 16, padding: 22, marginBottom: 20,
            }}>
              <div style={{
                fontSize: 11, color: C.muted, fontWeight: 700,
                letterSpacing: 0.8, textTransform: "uppercase",
                marginBottom: 14,
              }}>
                Input  ·  {result.duration_sec}s  ·  {result.filename}
              </div>
              <AudioPlayer
                b64={result.noisy_audio_b64}
                label="Noisy Input"
                color={C.muted}
              />
              <SpectrogramView
                b64={result.noisy_spectrogram_b64}
                title="Noisy Spectrogram"
              />
            </div>

            {/* DNN result */}
            <ModelResultPanel
              data={result.dnn}
              label="DNN"
              color={C.accent}
              archLabel="771 → 1024 → ResBlock → 512 → ResBlock → 257  |  BatchNorm + Dropout + Residual"
            />

            {/* LSTM result */}
            <ModelResultPanel
              data={result.lstm}
              label="LSTM + Attention"
              color={C.accent2}
              archLabel="BiLSTM(512) → Temporal Attention → Dense(256) → 257"
            />
          </section>
        )}
      </main>
    </div>
  );
}
