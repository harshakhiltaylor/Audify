// hooks/useEnhancement.js
import { useState, useCallback } from "react";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:8000/api/v1";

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
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server error ${res.status}`);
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
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server error ${res.status}`);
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
