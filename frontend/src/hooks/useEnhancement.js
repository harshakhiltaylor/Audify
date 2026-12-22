// hooks/useEnhancement.js
import { useState, useCallback } from "react";

const API_BASE = process.env.REACT_APP_API_URL || "/api/v1";

async function errorFrom(res) {
  const err = await res.json().catch(() => ({}));
  if (typeof err.detail === "string") return new Error(err.detail);
  if (res.status === 413) return new Error("File is too large. Try a shorter clip (under 4 MB).");
  return new Error(`Server error ${res.status}`);
}

export function useEnhancement() {
  const [loading, setLoading]   = useState(false);
  const [result,  setResult]    = useState(null);
  const [error,   setError]     = useState(null);

  const reset = useCallback(() => {
    setResult(null);
    setError(null);
  }, []);

  const enhanceFile = useCallback(async (noisyFile, cleanFile, modelType) => {
    setLoading(true); setError(null); setResult(null);
    const fd = new FormData();
    fd.append("noisy_file", noisyFile);
    if (cleanFile) fd.append("clean_file", cleanFile);
    try {
      const res = await fetch(`${API_BASE}/enhance?model_type=${modelType}`, {
        method: "POST", body: fd,
      });
      if (!res.ok) {
        throw await errorFrom(res);
      }
      setResult(await res.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  const enhanceMic = useCallback(async (audioB64, modelType) => {
    setLoading(true); setError(null); setResult(null);
    try {
      const res = await fetch(`${API_BASE}/enhance-mic`, {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify({ audio_b64: audioB64, model_type: modelType }),
      });
      if (!res.ok) {
        throw await errorFrom(res);
      }
      setResult(await res.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  return { loading, result, error, enhanceFile, enhanceMic, reset };
}
