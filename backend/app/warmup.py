"""
Run the audio pipeline once so its compiled code lands in the on-disk caches.

librosa compiles functions with Numba on first use, which takes many seconds on
a small CPU. The Dockerfile runs this at build time to ship the caches in the
image: python -m app.warmup
"""

import io

import numpy as np
import soundfile as sf

from app.utils.audio import compute_stft, istft_from_mag_phase, load_audio_bytes
from app.utils.metrics import compute_all_metrics
from app.utils.visualize import spectrogram_to_b64


def warm_up():
    noise = np.random.default_rng(0).normal(0, 0.1, 48000).astype(np.float32)
    for sample_rate in (16000, 48000):   # without and with resampling
        buf = io.BytesIO()
        sf.write(buf, noise, sample_rate, format="WAV")
        y = load_audio_bytes(buf.getvalue())
        mag, phase = compute_stft(y)
        out = istft_from_mag_phase(mag, phase, length=len(y))
    compute_all_metrics(y, y, out)
    spectrogram_to_b64(y, "warm-up")


if __name__ == "__main__":
    warm_up()
