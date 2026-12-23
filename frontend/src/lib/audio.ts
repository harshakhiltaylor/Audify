export const SAMPLE_RATE = 16000

export function base64ToBytes(b64: string) {
  const binary = atob(b64)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
  return bytes
}

/** Read the samples of a mono 16-bit WAV, the format the API returns. */
export function parseWav(bytes: Uint8Array<ArrayBuffer>) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  let pos = 12
  while (pos + 8 <= bytes.length) {
    const id = String.fromCharCode(...bytes.subarray(pos, pos + 4))
    const size = view.getUint32(pos + 4, true)
    if (id === "data") {
      const count = Math.floor(Math.min(size, bytes.length - pos - 8) / 2)
      const samples = new Float32Array(count)
      for (let i = 0; i < count; i++)
        samples[i] = view.getInt16(pos + 8 + i * 2, true) / 32768
      return samples
    }
    pos += 8 + size + (size % 2)
  }
  throw new Error("The server returned audio that can't be read.")
}

export function encodeWav(samples: Float32Array, sampleRate = SAMPLE_RATE) {
  const buffer = new ArrayBuffer(44 + samples.length * 2)
  const view = new DataView(buffer)
  const text = (at: number, s: string) =>
    [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)))
  text(0, "RIFF")
  view.setUint32(4, 36 + samples.length * 2, true)
  text(8, "WAVEfmt ")
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  text(36, "data")
  view.setUint32(40, samples.length * 2, true)
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]))
    view.setInt16(44 + i * 2, Math.round(s * 32767), true)
  }
  return new Blob([buffer], { type: "audio/wav" })
}

/** Convert any audio the browser can play to a 16 kHz mono WAV. */
export async function shrinkToWav(file: Blob) {
  const probe = new OfflineAudioContext(1, 1, SAMPLE_RATE)
  // decodeAudioData resamples to the context's rate.
  const decoded = await probe.decodeAudioData(await file.arrayBuffer())
  const mono = new Float32Array(decoded.length)
  for (let c = 0; c < decoded.numberOfChannels; c++) {
    const channel = decoded.getChannelData(c)
    for (let i = 0; i < mono.length; i++)
      mono[i] += channel[i] / decoded.numberOfChannels
  }
  return encodeWav(mono)
}
