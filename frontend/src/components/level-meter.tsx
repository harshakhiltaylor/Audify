import { useEffect, useRef } from "react"

const BARS = 40

/** Live microphone level, scrolling from right to left. */
export function LevelMeter({ analyser }: { analyser: AnalyserNode | null }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current!
    const ctx = canvas.getContext("2d")!
    const levels = new Array<number>(BARS).fill(0)
    const data = new Float32Array(1024)
    let frame = 0
    let last = 0

    const draw = () => {
      const { width, height } = canvas
      const step = width / BARS
      ctx.clearRect(0, 0, width, height)
      levels.forEach((level, i) => {
        const h = Math.max(6, level * height)
        ctx.fillStyle = analyser ? "#ffd66b" : "#4a4460"
        ctx.beginPath()
        ctx.roundRect(i * step + step * 0.28, (height - h) / 2, step * 0.44, h, step * 0.22)
        ctx.fill()
      })
    }
    const tick = (now: number) => {
      if (now - last > 60) {
        last = now
        analyser!.getFloatTimeDomainData(data)
        const rms = Math.sqrt(data.reduce((sum, v) => sum + v * v, 0) / data.length)
        levels.shift()
        levels.push(Math.min(1, Math.sqrt(rms) * 1.6))
        draw()
      }
      frame = requestAnimationFrame(tick)
    }
    draw()
    if (analyser) frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [analyser])

  return <canvas ref={canvasRef} width={800} height={160} aria-hidden="true" className="h-20 w-full" />
}
