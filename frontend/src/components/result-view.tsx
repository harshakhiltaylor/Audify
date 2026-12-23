import { Download, Pause, Play } from "lucide-react"
import { useEffect, useMemo, useRef, useState } from "react"
import { Scores } from "@/components/scores"
import { Button, buttonVariants } from "@/components/ui/button"
import { Segmented } from "@/components/ui/segmented"
import { usePlayer } from "@/hooks/use-player"
import type { Metrics, ModelId, Result, Version } from "@/lib/api"
import { MODEL_NAMES } from "@/lib/models"
import { computeSpectrogram, drawSpectrogram, frequencyToY, type Spectrogram } from "@/lib/spectrogram"
import { cn, formatTime } from "@/lib/utils"

type VersionId = Version["id"]

function SpectrogramLayer({ data, peak, className }: { data: Spectrogram; peak: number; className: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => drawSpectrogram(ref.current!, data, peak), [data, peak])
  return <canvas ref={ref} aria-hidden="true" className={cn("absolute inset-0 size-full", className)} />
}

export function ResultView({
  result,
  onActiveChange,
  onReset,
}: {
  result: Result
  onActiveChange: (id: VersionId) => void
  onReset: () => void
}) {
  const { versions, duration } = result
  const [active, setActive] = useState<VersionId>("noisy")
  const [previous, setPrevious] = useState<VersionId>("noisy")
  const { playing, time, toggle, seek } = usePlayer(versions, active, duration)
  const headingRef = useRef<HTMLHeadingElement>(null)

  const spectrograms = useMemo(
    () => versions.map((v) => ({ id: v.id, data: computeSpectrogram(v.samples) })),
    [versions],
  )
  const peak = Math.max(...spectrograms.map((s) => s.data.peak))

  const activeVersion = versions.find((v) => v.id === active)!
  const [downloadUrl, setDownloadUrl] = useState<string>()
  useEffect(() => {
    const url = URL.createObjectURL(activeVersion.wav)
    setDownloadUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [activeVersion])

  useEffect(() => headingRef.current?.focus({ preventScroll: true }), [])

  const choose = (id: VersionId) => {
    setPrevious(active)
    setActive(id)
    onActiveChange(id)
  }

  const scored = versions.filter((v): v is Version & { id: ModelId; metrics: Metrics } => !!v.metrics)
  const baseName = result.name.replace(/\.[^.]+$/, "")

  return (
    <section aria-labelledby="result-heading" className="rounded-3xl bg-card p-4 sm:p-7">
      <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 px-1">
        <div className="min-w-0">
          <h1 ref={headingRef} id="result-heading" tabIndex={-1} className="font-wide truncate pb-1 text-2xl outline-none sm:text-3xl">
            {baseName}
          </h1>
          <p className="mt-1 text-[15px] text-muted-foreground">
            Press play, then switch versions while it runs.
          </p>
        </div>
        <Button variant="secondary" onClick={onReset}>
          Clean another recording
        </Button>
      </div>

      <div className="relative mt-5 h-60 overflow-hidden rounded-xl bg-background has-focus-visible:ring-2 has-focus-visible:ring-ring sm:h-80">
        {spectrograms.map(({ id, data }) => (
          <SpectrogramLayer
            key={id}
            data={data}
            peak={peak}
            className={id === active ? "animate-wipe z-10" : id === previous ? "z-0" : "invisible"}
          />
        ))}
        {[1000, 4000].map((hz) => (
          <span
            key={hz}
            style={{ top: `${frequencyToY(hz) * 100}%` }}
            className="absolute left-2 z-20 -translate-y-1/2 rounded bg-background/75 px-1.5 text-xs text-foreground"
          >
            {hz / 1000} kHz
          </span>
        ))}
        <div
          aria-hidden="true"
          style={{ left: `${(time / duration) * 100}%` }}
          className="absolute inset-y-0 z-20 w-0.5 bg-foreground"
        />
        <input
          type="range"
          aria-label="Playback position"
          aria-valuetext={`${formatTime(time)} of ${formatTime(duration)}`}
          min={0}
          max={duration}
          step={0.01}
          value={time}
          onChange={(e) => seek(Number(e.target.value))}
          onKeyDown={(e) => {
            const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key]
            if (!step) return
            e.preventDefault()
            seek(Math.min(duration, Math.max(0, time + step)))
          }}
          className="absolute inset-0 z-30 size-full cursor-pointer opacity-0"
        />
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <Button size="lg" className="w-28" onClick={toggle}>
          {playing ? <Pause className="fill-current" /> : <Play className="fill-current" />}
          {playing ? "Pause" : "Play"}
        </Button>
        <p className="w-24 text-[15px] text-muted-foreground tabular-nums">
          {formatTime(time)} / {formatTime(duration)}
        </p>
        <Segmented
          label="Version"
          value={active}
          onChange={choose}
          options={versions.map((v) => ({ value: v.id, label: MODEL_NAMES[v.id] }))}
          className="w-full sm:order-none sm:w-auto sm:min-w-80"
        />
        <a
          href={downloadUrl}
          download={`${baseName} (${MODEL_NAMES[active]}).wav`}
          className={cn(buttonVariants({ variant: "ghost" }), "sm:ml-auto")}
        >
          <Download /> Download {MODEL_NAMES[active]}
        </a>
      </div>

      {scored.length > 0 && (
        <div className="mt-7 border-t px-1 pt-6">
          <Scores models={scored} />
        </div>
      )}
    </section>
  )
}
