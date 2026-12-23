# =============================================================================
# models/pipeline.py — Shared steps around both models
# =============================================================================

from typing import Callable

import numpy as np

from app.utils.audio import (
    band_limit, compute_stft, istft_from_mag_phase, log_magnitude
)

TARGET_LOUDNESS = -16.0   # dBFS, typical for the training data
FRAME           = 320     # 20 ms


def loudness(y: np.ndarray) -> float:
    """Level of the loud parts in dBFS, so pauses do not count."""
    n      = max(1, len(y) // FRAME)
    power  = [np.mean(part ** 2) for part in np.array_split(y, n)]
    return float(np.percentile(10 * np.log10(np.array(power) + 1e-12), 95))


def enhance(y_noisy: np.ndarray,
            predict: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """
    noisy waveform → match level → STFT → log-mag → predict → expm1
    → limit → ISTFT → original level

    predict maps log-magnitudes (N_BINS, T) to clean log-magnitudes (T, N_BINS).
    """
    # The features depend on volume. Microphone recordings are often far quieter
    # than the training audio, and the models then erase the voice itself.
    gain = 10 ** (np.clip(TARGET_LOUDNESS - loudness(y_noisy), -20, 40) / 20)

    mag, phase = compute_stft(y_noisy * np.float32(gain))
    log_clean  = predict(band_limit(log_magnitude(mag))).T
    clean      = np.expm1(np.clip(log_clean, 0, None))

    # Removing noise never adds energy. Without this limit the models put a
    # faint hum into silent passages.
    clean = np.minimum(clean, mag).astype(np.float32)
    return istft_from_mag_phase(clean, phase, length=len(y_noisy)) / np.float32(gain)
