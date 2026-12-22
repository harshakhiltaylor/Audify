# =============================================================================
# models/dnn_model.py
# Enhanced DNN: 771 → 1024 → 512 → 257
# Features: BatchNorm + Dropout + Residual connections
# =============================================================================

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Input, BatchNormalization, Dropout, Add, Activation
)
from tensorflow.keras.optimizers import Adam

from app.utils.audio import (
    compute_stft, log_magnitude, band_limit, stack_context,
    istft_from_mag_phase, INPUT_DIM, N_BINS
)


# ── Residual Block ─────────────────────────────────────────────────────────────
def residual_block(x, units: int, dropout_rate: float, name: str):
    shortcut = x
    out = Dense(units, use_bias=False, name=f"{name}_d1")(x)
    out = BatchNormalization(name=f"{name}_bn1")(out)
    out = Activation("relu", name=f"{name}_r1")(out)
    out = Dropout(dropout_rate, name=f"{name}_drop1")(out)
    out = Dense(units, use_bias=False, name=f"{name}_d2")(out)
    out = BatchNormalization(name=f"{name}_bn2")(out)
    if shortcut.shape[-1] != units:
        shortcut = Dense(units, use_bias=False, name=f"{name}_proj")(shortcut)
        shortcut = BatchNormalization(name=f"{name}_proj_bn")(shortcut)
    out = Add(name=f"{name}_add")([out, shortcut])
    out = Activation("relu", name=f"{name}_r2")(out)
    return out


# ── Model Builder ──────────────────────────────────────────────────────────────
def build_dnn(input_dim:    int   = INPUT_DIM,
              hidden1:      int   = 1024,
              hidden2:      int   = 512,
              output_dim:   int   = N_BINS,
              dropout_rate: float = 0.2,
              lr:           float = 1e-3) -> tf.keras.Model:
    """
    Enhanced DNN with residual connections.
    Architecture: 771 → 1024 → ResBlock(1024) → 512 → ResBlock(512) → 257
    """
    inp = Input(shape=(input_dim,), name="noisy_features")

    x = Dense(hidden1, use_bias=False, name="entry_dense")(inp)
    x = BatchNormalization(name="entry_bn")(x)
    x = Activation("relu", name="entry_relu")(x)
    x = Dropout(dropout_rate, name="entry_drop")(x)

    x = residual_block(x, hidden1, dropout_rate, "res1")

    x = Dense(hidden2, use_bias=False, name="trans_dense")(x)
    x = BatchNormalization(name="trans_bn")(x)
    x = Activation("relu", name="trans_relu")(x)
    x = Dropout(dropout_rate, name="trans_drop")(x)

    x = residual_block(x, hidden2, dropout_rate, "res2")

    out = Dense(output_dim, activation="linear", name="output")(x)

    model = Model(inputs=inp, outputs=out, name="EnhancedDNN")
    model.compile(optimizer=Adam(lr), loss="mse", metrics=["mae"])
    return model


# ── Inference ──────────────────────────────────────────────────────────────────
def enhance_with_dnn(y_noisy:  np.ndarray,
                      model:    tf.keras.Model,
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
    Y_pred     = model.predict(X_norm, batch_size=512, verbose=0)
    enh_mag    = np.expm1(np.clip(Y_pred.T, 0, None)).astype(np.float32)
    return istft_from_mag_phase(enh_mag, phase, length=len(y_noisy))
