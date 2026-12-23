# =============================================================================
# models/lstm_model.py
# BiLSTM + Temporal Attention: (T_SEQ, N_BINS) → 257
# Architecture and training: training/train.py
# =============================================================================

import numpy as np
import onnxruntime as ort

from app.models.pipeline import enhance
from app.models.runtime import run_model
from app.utils.audio import build_lstm_sequences


def enhance_with_lstm(y_noisy:   np.ndarray,
                       model:     ort.InferenceSession,
                       lstm_mean: np.ndarray,
                       lstm_std:  np.ndarray) -> np.ndarray:
    """Enhance a waveform. The model sees normalized 11-frame sequences."""
    return enhance(y_noisy, lambda log_mag: run_model(
        model, (build_lstm_sequences(log_mag) - lstm_mean) / lstm_std
    ))
