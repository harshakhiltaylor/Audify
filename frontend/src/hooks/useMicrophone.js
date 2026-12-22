// hooks/useMicrophone.js
import { useState, useRef, useCallback } from "react";

export function useMicrophone() {
  const [recording, setRecording] = useState(false);
  const [seconds,   setSeconds]   = useState(0);
  const [micError,  setMicError]  = useState(null);

  const mediaRef  = useRef(null);
  const chunksRef = useRef([]);
  const timerRef  = useRef(null);

  const start = useCallback(async () => {
    setMicError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr     = new MediaRecorder(stream, { mimeType: "audio/webm" });
      chunksRef.current = [];
      mr.ondataavailable = e => { if (e.data.size > 0) chunksRef.current.push(e.data); };
      mr.start(100);
      mediaRef.current = mr;
      setRecording(true); setSeconds(0);
      timerRef.current = setInterval(() => setSeconds(s => s + 1), 1000);
    } catch (e) {
      setMicError("Microphone access denied: " + e.message);
    }
  }, []);

  const stop = useCallback(() => {
    return new Promise(resolve => {
      clearInterval(timerRef.current);
      setRecording(false);
      const mr = mediaRef.current;
      if (!mr) { resolve(null); return; }
      mr.onstop = async () => {
        mr.stream.getTracks().forEach(t => t.stop());
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        const ab   = await blob.arrayBuffer();
        const b64  = btoa(String.fromCharCode(...new Uint8Array(ab)));
        resolve(b64);
      };
      mr.stop();
    });
  }, []);

  return { recording, seconds, micError, start, stop };
}
