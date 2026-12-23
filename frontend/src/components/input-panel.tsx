import { FileAudio, Mic, Plus, Square, Upload, X } from "lucide-react"
import { type DragEvent, type ReactNode, useId, useRef, useState } from "react"
import { LevelMeter } from "@/components/level-meter"
import { Button } from "@/components/ui/button"
import { Segmented } from "@/components/ui/segmented"
import { useRecorder } from "@/hooks/use-recorder"
import { MAX_SECONDS, type ModelChoice, wakeServer } from "@/lib/api"
import { cn, formatTime } from "@/lib/utils"

export type Submit = (noisy: File, clean: File | undefined, model: ModelChoice) => void

const formatSize = (bytes: number) =>
  bytes < 1e6 ? `${Math.max(1, Math.round(bytes / 1e3))} KB` : `${(bytes / 1e6).toFixed(1)} MB`

const SAMPLES = [
  { id: 1, label: "Mild noise" },
  { id: 2, label: "Heavy noise" },
]

async function loadSample(id: number) {
  const get = async (kind: string) => {
    const res = await fetch(`/samples/sample-${id}-${kind}.wav`)
    if (!res.ok) throw new Error("The sample didn't load. Try again.")
    return new File([await res.blob()], kind === "noisy" ? `Sample ${id}.wav` : "Clean version.wav", {
      type: "audio/wav",
    })
  }
  return Promise.all([get("noisy"), get("clean")])
}

function FileField({
  file,
  onChange,
  children,
  className,
}: {
  file?: File
  onChange: (file?: File) => void
  children: ReactNode
  className: string
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const id = useId()
  const [over, setOver] = useState(false)

  const drop = (e: DragEvent) => {
    e.preventDefault()
    setOver(false)
    if (e.dataTransfer.files[0]) onChange(e.dataTransfer.files[0])
  }

  if (file)
    return (
      <div className="flex items-center gap-3 rounded-xl bg-muted p-3 pl-4">
        <FileAudio className="size-5 shrink-0 text-primary" aria-hidden="true" />
        <div className="min-w-0 flex-1">
          <p className="truncate font-medium">{file.name}</p>
          <p className="text-sm text-muted-foreground">{formatSize(file.size)}</p>
        </div>
        <Button variant="ghost" size="icon" aria-label={`Remove ${file.name}`} onClick={() => onChange(undefined)}>
          <X />
        </Button>
      </div>
    )

  return (
    <label
      htmlFor={id}
      onDragOver={(e) => {
        e.preventDefault()
        setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={drop}
      className={cn(
        "flex items-center justify-center rounded-xl border border-dashed border-input transition-colors hover:border-foreground has-focus-visible:ring-2 has-focus-visible:ring-ring",
        over && "border-primary bg-accent",
        className,
      )}
    >
      <input
        ref={inputRef}
        id={id}
        type="file"
        accept="audio/*,.wav,.mp3,.flac,.m4a,.ogg,.webm"
        className="sr-only"
        onChange={(e) => onChange(e.target.files?.[0])}
      />
      {children}
    </label>
  )
}

export function InputPanel({
  error,
  onSubmit,
  onError,
}: {
  error: string | null
  onSubmit: Submit
  onError: (message: string | null) => void
}) {
  const [mode, setMode] = useState<"upload" | "record">("upload")
  const [model, setModel] = useState<ModelChoice>("all")
  const [noisy, setNoisy] = useState<File>()
  const [clean, setClean] = useState<File>()
  const recorder = useRecorder(MAX_SECONDS, (file) => onSubmit(file, undefined, model))
  const message = recorder.error ?? error

  const changeNoisy = (file?: File) => {
    setNoisy(file)
    if (file) wakeServer()
    else setClean(undefined)
    onError(null)
  }

  const trySample = async (id: number) => {
    try {
      const [n, c] = await loadSample(id)
      onSubmit(n, c, model)
    } catch (e) {
      onError(e instanceof Error ? e.message : "The sample didn't load. Try again.")
    }
  }

  return (
    <div className="rounded-3xl bg-card p-5 sm:p-7">
      <Segmented
        label="Audio source"
        value={mode}
        onChange={(m) => {
          if (recorder.recording) return
          setMode(m)
          onError(null)
        }}
        options={[
          { value: "upload", label: "Upload a file" },
          { value: "record", label: "Record" },
        ]}
      />

      <div className="mt-4">
        {mode === "upload" ? (
          <div className="space-y-2">
            <FileField file={noisy} onChange={changeNoisy} className="h-40 flex-col gap-1 px-4 text-center">
              <Upload className="mb-2 size-6 text-primary" aria-hidden="true" />
              <span className="text-lg font-semibold">Drop a noisy recording here</span>
              <span className="text-[15px] text-muted-foreground">or choose a file, up to two minutes long</span>
            </FileField>
            {noisy && (
              <FileField file={clean} onChange={setClean} className="h-14 gap-2 px-4 text-[15px]">
                <Plus className="size-4 text-primary" aria-hidden="true" />
                <span>Add the clean original to get scores</span>
              </FileField>
            )}
          </div>
        ) : (
          <div className="flex h-40 flex-col items-center justify-center rounded-xl bg-muted px-5">
            <LevelMeter analyser={recorder.analyser} />
            <p className="mt-2 text-[15px] text-muted-foreground tabular-nums" aria-live="off">
              {recorder.recording
                ? `${formatTime(recorder.seconds)} of ${formatTime(MAX_SECONDS)}`
                : "Record somewhere noisy, or play music nearby"}
            </p>
          </div>
        )}
      </div>

      <div className="mt-5">
        <p className="mb-2 text-[15px] font-medium">Clean it with</p>
        <Segmented
          label="Model"
          value={model}
          onChange={setModel}
          options={[
            { value: "all", label: "All" },
            { value: "v2", label: "BiLSTM v2" },
            { value: "lstm", label: "BiLSTM" },
            { value: "dnn", label: "DNN" },
          ]}
        />
      </div>

      {message && (
        <p role="alert" className="mt-4 text-[15px] text-destructive">
          {message}
        </p>
      )}

      <div className="mt-5">
        {mode === "upload" ? (
          <Button size="lg" className="w-full" disabled={!noisy} onClick={() => noisy && onSubmit(noisy, clean, model)}>
            Remove the noise
          </Button>
        ) : recorder.recording ? (
          <Button size="lg" className="w-full" onClick={recorder.stop}>
            <Square className="fill-current" /> Stop and remove the noise
          </Button>
        ) : (
          <Button size="lg" className="w-full" onClick={() => {
              wakeServer()
              void recorder.start()
            }}>
            <Mic /> Start recording
          </Button>
        )}
      </div>

      {!recorder.recording && (
        <div className="mt-5 flex items-center gap-2 border-t pt-5">
          <p className="mr-auto text-[15px] text-muted-foreground">Or try a sample</p>
          {SAMPLES.map((s) => (
            <Button key={s.id} variant="secondary" onClick={() => trySample(s.id)}>
              {s.label}
            </Button>
          ))}
        </div>
      )}
    </div>
  )
}
