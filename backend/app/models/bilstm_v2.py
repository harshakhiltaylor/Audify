# =============================================================================
# models/bilstm_v2.py — Dual-path BiLSTM that predicts a complex STFT mask
# Architecture and training: training/v2
# =============================================================================

import librosa
import numpy as np
import onnxruntime as ort

from app.utils.audio import SAMPLE_RATE

N_FFT, HOP = 512, 256
WINDOW = np.sqrt(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)
LEVEL  = 0.08   # RMS the model was trained at
# The input stays this far below the result, so a voice the model misjudges is faint
# instead of gone. Quieter values score better but lose words in real recordings.
FLOOR  = 10 ** (-20 / 20)
CHUNK, CONTEXT = 625, 125   # frames: 10 s at a time, plus 2 s on each side


def highpass(y: np.ndarray, cutoff: float = 80.0) -> np.ndarray:
    """Remove rumble below the voice, with the filter used in training."""
    n = len(y) + SAMPLE_RATE   # padding keeps the end from wrapping to the start
    r = (np.fft.rfftfreq(n, 1 / SAMPLE_RATE) / cutoff) ** 4
    return np.fft.irfft(np.fft.rfft(y, n) * r / np.sqrt(1 + r ** 2), n)[:len(y)].astype(np.float32)


def predict_mask(model: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    """Run long recordings in overlapping parts to keep memory flat."""
    parts = []
    for start in range(0, len(x), CHUNK):
        first = max(0, start - CONTEXT)
        out   = model.run(None, {"noisy": x[None, first:start + CHUNK + CONTEXT]})[0][0]
        parts.append(out[start - first:start - first + CHUNK])
    return np.concatenate(parts)


def enhance_with_bilstm_v2(y_noisy: np.ndarray, model: ort.InferenceSession) -> np.ndarray:
    """Enhance a waveform. The model looks both ways in time."""
    y    = highpass(y_noisy)
    gain = np.float32(LEVEL / (np.sqrt(np.mean(y ** 2)) + 1e-5))
    spec = librosa.stft(y * gain, n_fft=N_FFT, hop_length=HOP, window=WINDOW, pad_mode="reflect")
    x    = np.stack([spec.real, spec.imag], -1).transpose(1, 0, 2).astype(np.float32)
    mask = predict_mask(model, x).transpose(1, 0, 2)
    mask  = mask[..., 0] + 1j * mask[..., 1]
    clean = spec * (mask + (1 - mask) * FLOOR)
    return (librosa.istft(clean, hop_length=HOP, n_fft=N_FFT, window=WINDOW, length=len(y)) / gain).astype(np.float32)
