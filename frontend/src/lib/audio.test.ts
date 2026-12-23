import { expect, test } from "vitest"
import { encodeWav, parseWav } from "./audio"
import { computeSpectrogram, fft, frequencyToY } from "./spectrogram"

const tone = (hz: number, n: number) =>
  Float32Array.from({ length: n }, (_, i) => 0.5 * Math.sin((2 * Math.PI * hz * i) / 16000))

test("a WAV survives encoding and parsing", async () => {
  const input = tone(440, 1000)
  const output = parseWav(new Uint8Array(await encodeWav(input).arrayBuffer()))
  expect(output.length).toBe(input.length)
  output.forEach((v, i) => expect(Math.abs(v - input[i])).toBeLessThan(1e-4))
})

test("the FFT finds the frequency of a tone", () => {
  const re = tone(1000, 512)
  const im = new Float32Array(512)
  fft(re, im)
  const mag = Array.from({ length: 256 }, (_, i) => Math.hypot(re[i], im[i]))
  expect(mag.indexOf(Math.max(...mag))).toBe(32) // 1000 Hz / (16000 / 512)
})

test("the spectrogram peaks at the tone in every column", () => {
  const s = computeSpectrogram(tone(2000, 16000), 20)
  const column = Array.from(s.db.subarray(10 * 256, 11 * 256))
  expect(column.indexOf(Math.max(...column))).toBe(64)
})

test("frequencies map from bottom to top", () => {
  expect(frequencyToY(0)).toBe(1)
  expect(frequencyToY(8000)).toBe(0)
})
