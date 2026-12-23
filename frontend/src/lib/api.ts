import { base64ToBytes, parseWav, shrinkToWav } from "./audio"

const API_BASE = import.meta.env.VITE_API_URL ?? "/api/v1"

/** The host rejects request bodies above 4.5 MB; leave room for form overhead. */
const MAX_UPLOAD_BYTES = 4_300_000
export const MAX_SECONDS = 120

/** Start the server while the visitor is still choosing a recording. */
export function wakeServer() {
  fetch(`${API_BASE}/health`).catch(() => {})
}

export type ModelChoice = "all" | ModelId
export type ModelId = "v2" | "lstm" | "dnn"

export interface Metrics {
  pesq_noisy: number
  pesq_enhanced: number
  stoi_noisy: number
  stoi_enhanced: number
  segsnr_noisy: number
  segsnr_enhanced: number
}

export interface Version {
  id: "noisy" | ModelId
  samples: Float32Array<ArrayBuffer>
  wav: Blob
  metrics?: Metrics
}

export interface Result {
  name: string
  duration: number
  versions: Version[]
}

interface ApiResponse {
  duration_sec: number
  noisy_audio_b64: string
  v2?: { audio_b64: string; metrics?: Metrics }
  dnn?: { audio_b64: string; metrics?: Metrics }
  lstm?: { audio_b64: string; metrics?: Metrics }
}

function toVersion(id: Version["id"], b64: string, metrics?: Metrics): Version {
  const bytes = base64ToBytes(b64)
  return { id, samples: parseWav(bytes), wav: new Blob([bytes], { type: "audio/wav" }), metrics }
}

async function fitUpload(noisy: File, clean?: File): Promise<[Blob, Blob | undefined]> {
  const size = (a: Blob, b?: Blob) => a.size + (b?.size ?? 0)
  if (size(noisy, clean) <= MAX_UPLOAD_BYTES) return [noisy, clean]
  let small: [Blob, Blob | undefined]
  try {
    small = [await shrinkToWav(noisy), clean && (await shrinkToWav(clean))]
  } catch {
    throw new Error("This file is too large to upload. Try a clip under 4 MB.")
  }
  if (size(...small) > MAX_UPLOAD_BYTES)
    throw new Error(
      clean
        ? "These recordings are too long together. Use clips under one minute, or remove the clean version."
        : "This recording is too long. Use a clip under two minutes.",
    )
  return small
}

export async function enhance(
  noisy: File,
  clean: File | undefined,
  model: ModelChoice,
  signal: AbortSignal,
): Promise<Result> {
  const [noisyBody, cleanBody] = await fitUpload(noisy, clean)
  signal.throwIfAborted()

  const form = new FormData()
  form.append("noisy_file", noisyBody, noisy.name)
  if (cleanBody) form.append("clean_file", cleanBody, clean!.name)

  let res: Response
  try {
    res = await fetch(`${API_BASE}/enhance?model_type=${model}&plots=false`, {
      method: "POST",
      body: form,
      signal,
    })
  } catch (e) {
    if (signal.aborted) throw e
    throw new Error("Can't reach the server. Check your connection and try again.")
  }
  if (!res.ok) {
    const { detail } = await res.json().catch(() => ({ detail: null }))
    throw new Error(
      typeof detail === "string"
        ? detail
        : `The server couldn't process this recording (error ${res.status}). Try again.`,
    )
  }

  const data: ApiResponse = await res.json()
  const versions = [toVersion("noisy", data.noisy_audio_b64)]
  for (const id of ["v2", "lstm", "dnn"] as const) {
    const out = data[id]
    if (out) versions.push(toVersion(id, out.audio_b64, out.metrics))
  }
  return { name: noisy.name, duration: data.duration_sec, versions }
}
