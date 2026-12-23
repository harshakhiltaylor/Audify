# =============================================================================
# models/dnn_model.py
# Residual DNN: 771 → 1024 → 512 → 257
# Architecture and training: training/train.py
# =============================================================================

import numpy as np
import onnxruntime as ort

from app.models.runtime import run_model
from app.utils.audio import (
    compute_stft, log_magnitude, band_limit, stack_context,
    istft_from_mag_phase
)


# ── Inference ──────────────────────────────────────────────────────────────────
def enhance_with_dnn(y_noisy:  np.ndarray,
                      model:    ort.InferenceSession,
                      mean_vec: np.ndarray,
                      std_vec:  np.ndarray) -> np.ndarray:
    """
    Full DNN inference pipeline.
    noisy waveform → STFT → log-mag → context stack
    → normalize → DNN → expm1 → ISTFT → enhanced waveform
    """
    mag, phase = compute_stft(y_noisy)
    log_mag    = band_limit(log_magnitude(mag))
    X          = stack_context(log_mag)
    X_norm     = (X - mean_vec) / std_vec
    Y_pred     = run_model(model, X_norm)
    enh_mag    = np.expm1(np.clip(Y_pred.T, 0, None)).astype(np.float32)
    return istft_from_mag_phase(enh_mag, phase, length=len(y_noisy))
