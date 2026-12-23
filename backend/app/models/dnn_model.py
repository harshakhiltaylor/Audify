# =============================================================================
# models/dnn_model.py
# Residual DNN: 771 → 1024 → 512 → 257
# Architecture and training: training/train.py
# =============================================================================

import numpy as np
import onnxruntime as ort

from app.models.pipeline import enhance
from app.models.runtime import run_model
from app.utils.audio import stack_context


def enhance_with_dnn(y_noisy:  np.ndarray,
                      model:    ort.InferenceSession,
                      mean_vec: np.ndarray,
                      std_vec:  np.ndarray) -> np.ndarray:
    """Enhance a waveform. The model sees normalized 3-frame context."""
    return enhance(y_noisy, lambda log_mag: run_model(
        model, (stack_context(log_mag) - mean_vec) / std_vec
    ))
