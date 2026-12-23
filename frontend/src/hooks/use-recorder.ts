import { useCallback, useEffect, useRef, useState } from "react"

/** Safari records MP4/AAC, other browsers WebM/Opus. */
const pickMimeType = () =>
  ["audio/webm", "audio/mp4"].find((t) => MediaRecorder.isTypeSupported(t))

export function useRecorder(maxSeconds: number, onDone: (file: File) => void) {
  const [seconds, setSeconds] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const cleanupRef = useRef<(() => void) | null>(null)
  const mountedRef = useRef(true)
  const onDoneRef = useRef(onDone)
  useEffect(() => {
    onDoneRef.current = onDone
  })

  const stop = useCallback(() => {
    if (recorderRef.current?.state === "recording") recorderRef.current.stop()
  }, [])

  const start = useCallback(async () => {
    setError(null)
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        // The browser's own noise removal would hide what the models do.
        audio: { noiseSuppression: false, echoCancellation: false },
      })
    } catch {
      setError("Audify can't use your microphone. Allow access in your browser settings, then try again.")
      return
    }
    if (!mountedRef.current) {
      stream.getTracks().forEach((t) => t.stop())
      return
    }

    const ctx = new AudioContext()
    const node = ctx.createAnalyser()
    node.fftSize = 1024
    ctx.createMediaStreamSource(stream).connect(node)

    const recorder = new MediaRecorder(stream, { mimeType: pickMimeType() })
    const chunks: Blob[] = []
    const startedAt = performance.now()
    const timer = window.setInterval(() => {
      const elapsed = (performance.now() - startedAt) / 1000
      setSeconds(elapsed)
      if (elapsed >= maxSeconds - 1) stop()
    }, 200)
    cleanupRef.current = () => {
      window.clearInterval(timer)
      stream.getTracks().forEach((t) => t.stop())
      void ctx.close()
      recorderRef.current = null
      cleanupRef.current = null
    }
    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) chunks.push(e.data)
    }
    recorder.onstop = () => {
      cleanupRef.current?.()
      if (!mountedRef.current) return
      setAnalyser(null)
      const ext = recorder.mimeType.includes("mp4") ? "m4a" : "webm"
      onDoneRef.current(new File(chunks, `Recording.${ext}`, { type: recorder.mimeType }))
    }
    recorder.start(250)
    recorderRef.current = recorder
    setSeconds(0)
    setAnalyser(node)
  }, [maxSeconds, stop])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      cleanupRef.current?.()
    }
  }, [])

  return { recording: analyser !== null, analyser, seconds, error, start, stop }
}
