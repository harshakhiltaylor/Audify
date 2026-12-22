// hooks/useMicrophone.js
import { useState, useRef, useCallback } from "react";

// Safari records MP4/AAC, other browsers WebM/Opus.
const pickMimeType = () =>
  ["audio/webm", "audio/mp4"].find(t => MediaRecorder.isTypeSupported(t));

const blobToBase64 = blob => new Promise((resolve, reject) => {
  const reader = new FileReader();
  reader.onload  = () => resolve(reader.result.slice(reader.result.indexOf(",") + 1));
  reader.onerror = () => reject(reader.error);
  reader.readAsDataURL(blob);
});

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
      const mr     = new MediaRecorder(stream, { mimeType: pickMimeType() });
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
        const blob = new Blob(chunksRef.current, { type: mr.mimeType });
        resolve(await blobToBase64(blob));
      };
      mr.stop();
    });
  }, []);

  return { recording, seconds, micError, start, stop };
}
