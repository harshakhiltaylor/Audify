import { SAMPLE_RATE } from "./audio"

const N = 512
const BINS = N / 2
const RANGE_DB = 72
/** Values above 1 give low frequencies, where speech lives, more height. */
const WARP = 1.7

/** The background shader's colors, from silent to loud. */
const RAMP = [
  [10, 10, 10],
  [63, 60, 187],
  [219, 75, 143],
  [255, 214, 107],
]
const LUT = Array.from({ length: 256 }, (_, i) => {
  const x = (i / 255) * (RAMP.length - 1)
  const k = Math.min(Math.floor(x), RAMP.length - 2)
  return RAMP[k].map((v, c) => v + (RAMP[k + 1][c] - v) * (x - k))
})

const WINDOW = Float32Array.from(
  { length: N },
  (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N),
)

/** In-place radix-2 FFT. The length must be a power of two. */
export function fft(re: Float32Array, im: Float32Array) {
  const n = re.length
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1
    for (; j & bit; bit >>= 1) j ^= bit
    j ^= bit
    if (i < j) {
      ;[re[i], re[j]] = [re[j], re[i]]
      ;[im[i], im[j]] = [im[j], im[i]]
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const angle = (-2 * Math.PI) / len
    for (let k = 0; k < len / 2; k++) {
      const cr = Math.cos(angle * k)
      const ci = Math.sin(angle * k)
      for (let i = k; i < n; i += len) {
        const j = i + len / 2
        const tr = re[j] * cr - im[j] * ci
        const ti = re[j] * ci + im[j] * cr
        re[j] = re[i] - tr
        im[j] = im[i] - ti
        re[i] += tr
        im[i] += ti
      }
    }
  }
}

export interface Spectrogram {
  columns: number
  /** Level in dB, column by column. */
  db: Float32Array
  peak: number
}

export function computeSpectrogram(samples: Float32Array, columns = 900): Spectrogram {
  const db = new Float32Array(columns * BINS)
  const re = new Float32Array(N)
  const im = new Float32Array(N)
  let peak = -Infinity
  for (let c = 0; c < columns; c++) {
    const start = Math.round((c / (columns - 1)) * samples.length - N / 2)
    for (let i = 0; i < N; i++) re[i] = (samples[start + i] ?? 0) * WINDOW[i]
    im.fill(0)
    fft(re, im)
    for (let b = 0; b < BINS; b++) {
      const v = 10 * Math.log10(re[b] ** 2 + im[b] ** 2 + 1e-10)
      db[c * BINS + b] = v
      if (v > peak) peak = v
    }
  }
  return { columns, db, peak }
}

/** Draw with a shared peak, so versions can be compared by brightness. */
export function drawSpectrogram(canvas: HTMLCanvasElement, s: Spectrogram, peak: number) {
  const height = 320
  canvas.width = s.columns
  canvas.height = height
  const ctx = canvas.getContext("2d")!
  const image = ctx.createImageData(s.columns, height)
  for (let y = 0; y < height; y++) {
    const pos = (1 - (y + 0.5) / height) ** WARP * (BINS - 1)
    const lo = Math.floor(pos)
    const hi = Math.min(lo + 1, BINS - 1)
    for (let c = 0; c < s.columns; c++) {
      const a = s.db[c * BINS + lo]
      const v = a + (s.db[c * BINS + hi] - a) * (pos - lo)
      const level = Math.max(0, Math.min(1, (v - peak + RANGE_DB) / RANGE_DB))
      const color = LUT[Math.round(level * 255)]
      const at = (y * s.columns + c) * 4
      image.data[at] = color[0]
      image.data[at + 1] = color[1]
      image.data[at + 2] = color[2]
      image.data[at + 3] = 255
    }
  }
  ctx.putImageData(image, 0, 0)
}

/** Vertical position of a frequency, from 0 (top) to 1 (bottom). */
export const frequencyToY = (hz: number) => 1 - (hz / (SAMPLE_RATE / 2)) ** (1 / WARP)
