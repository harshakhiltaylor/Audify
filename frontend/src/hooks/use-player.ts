import { useCallback, useEffect, useRef, useState } from "react"
import type { Version } from "@/lib/api"
import { SAMPLE_RATE } from "@/lib/audio"

/** Quiet recordings play up to this many times louder, every version alike. */
const MAX_BOOST = 5

function playbackBoost(versions: Version[]) {
  let peak = 0
  for (const v of versions) for (const s of v.samples) peak = Math.max(peak, Math.abs(s))
  return peak > 0 ? Math.min(MAX_BOOST, Math.max(1, 0.9 / peak)) : 1
}

interface Playback {
  gains: Map<string, GainNode>
  startedAt: number
  stop: () => void
}

/**
 * Plays every version at once and only lets the active one through, so
 * switching never loses the position.
 */
export function usePlayer(versions: Version[], active: string, duration: number) {
  const [playing, setPlaying] = useState(false)
  const [time, setTime] = useState(0)
  const ctxRef = useRef<AudioContext | null>(null)
  const playbackRef = useRef<Playback | null>(null)
  const activeRef = useRef(active)

  const halt = useCallback(() => {
    playbackRef.current?.stop()
    playbackRef.current = null
    setPlaying(false)
  }, [])

  const playFrom = useCallback(
    (offset: number) => {
      playbackRef.current?.stop()
      const ctx = (ctxRef.current ??= new AudioContext())
      void ctx.resume()
      const gains = new Map<string, GainNode>()
      const master = ctx.createGain()
      master.gain.value = playbackBoost(versions)
      master.connect(ctx.destination)
      const sources = versions.map((v) => {
        const buffer = ctx.createBuffer(1, v.samples.length, SAMPLE_RATE)
        buffer.copyToChannel(v.samples, 0)
        const gain = ctx.createGain()
        gain.gain.value = v.id === activeRef.current ? 1 : 0
        const source = ctx.createBufferSource()
        source.buffer = buffer
        source.connect(gain).connect(master)
        source.start(0, offset)
        gains.set(v.id, gain)
        return source
      })
      playbackRef.current = {
        gains,
        startedAt: ctx.currentTime - offset,
        stop: () => sources.forEach((s) => s.stop()),
      }
      setTime(offset)
      setPlaying(true)
    },
    [versions],
  )

  useEffect(() => {
    activeRef.current = active
    const now = ctxRef.current?.currentTime ?? 0
    playbackRef.current?.gains.forEach((gain, id) =>
      gain.gain.setTargetAtTime(id === active ? 1 : 0, now, 0.012),
    )
  }, [active])

  useEffect(() => {
    if (!playing) return
    let frame = 0
    const tick = () => {
      const playback = playbackRef.current
      if (!playback || !ctxRef.current) return
      const t = ctxRef.current.currentTime - playback.startedAt
      if (t >= duration) {
        halt()
        setTime(0)
        return
      }
      setTime(Math.max(0, t))
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [playing, duration, halt])

  useEffect(
    () => () => {
      playbackRef.current?.stop()
      playbackRef.current = null
      void ctxRef.current?.close()
      ctxRef.current = null
    },
    [],
  )

  const toggle = () => (playing ? halt() : playFrom(time))
  const seek = (t: number) => (playing ? playFrom(t) : setTime(t))
  return { playing, time, toggle, seek }
}
