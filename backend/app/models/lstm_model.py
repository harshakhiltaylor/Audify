# =============================================================================
# models/lstm_model.py
# BiLSTM + Temporal Attention: (T_SEQ, N_BINS) → 257
# Architecture and training: training/train.py
# =============================================================================

import numpy as np
import onnxruntime as ort

from app.models.runtime import run_model
from app.utils.audio import (
    compute_stft, log_magnitude, band_limit, build_lstm_sequences,
    istft_from_mag_phase
)


# ── Inference ──────────────────────────────────────────────────────────────────
def enhance_with_lstm(y_noisy:   np.ndarray,
                       model:     ort.InferenceSession,
                       lstm_mean: np.ndarray,
                       lstm_std:  np.ndarray) -> np.ndarray:
    """
    Full LSTM inference pipeline.
    noisy waveform → STFT → log-mag → sliding windows
    → normalize → LSTM → expm1 → ISTFT → enhanced waveform
    """
    mag, phase = compute_stft(y_noisy)
    log_mag    = band_limit(log_magnitude(mag))
    X_seq      = build_lstm_sequences(log_mag)
    X_norm     = (X_seq - lstm_mean) / lstm_std
    Y_pred     = run_model(model, X_norm)
    enh_mag    = np.expm1(np.clip(Y_pred.T, 0, None)).astype(np.float32)
    return istft_from_mag_phase(enh_mag, phase, length=len(y_noisy))
