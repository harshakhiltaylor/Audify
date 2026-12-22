# =============================================================================
# models/lstm_model.py
# BiLSTM + Temporal Attention: (T_SEQ, N_BINS) → 257
# =============================================================================

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Input, LSTM, Bidirectional,
    BatchNormalization, Dropout, Activation,
    Multiply, Flatten, Reshape, Lambda
)
from tensorflow.keras.optimizers import Adam

from app.utils.audio import (
    compute_stft, log_magnitude, band_limit, build_lstm_sequences,
    istft_from_mag_phase, N_BINS, T_SEQ
)


# ── Attention Layer ────────────────────────────────────────────────────────────
def attention_layer(inputs, name="attn"):
    """
    Soft temporal attention over LSTM hidden states.
    Returns: (context_vector, attention_weights)
    """
    score   = Dense(1, activation="tanh", name=f"{name}_score")(inputs)
    score   = Flatten(name=f"{name}_flat")(score)
    weights = Activation("softmax", name=f"{name}_softmax")(score)
    w_exp   = Reshape((inputs.shape[1], 1), name=f"{name}_reshape")(weights)
    context = Multiply(name=f"{name}_mul")([inputs, w_exp])
    context = Lambda(lambda x: tf.reduce_sum(x, axis=1),
                     name=f"{name}_ctx")(context)
    return context, weights


# ── Model Builder ──────────────────────────────────────────────────────────────
def build_lstm_attention(t_seq:       int   = T_SEQ,
                          n_bins:      int   = N_BINS,
                          lstm_units:  int   = 512,
                          dense_units: int   = 256,
                          dropout:     float = 0.2,
                          lr:          float = 1e-3):
    """
    Bidirectional LSTM with temporal attention.
    Architecture:
        Input(T_SEQ=11, N_BINS=257)
        → BiLSTM(512) [returns sequences]
        → Temporal Attention → context (1024,)
        → Dense(256) + BN + ReLU + Dropout
        → Dense(257, linear)

    Returns:
        train_model : used for training / inference
        debug_model : also returns attention weights (for visualization)
    """
    inp = Input(shape=(t_seq, n_bins), name="noisy_seq")

    lstm_out = Bidirectional(
        LSTM(lstm_units, return_sequences=True,
             dropout=dropout, recurrent_dropout=0.1),
        name="bilstm"
    )(inp)

    context, attn_weights = attention_layer(lstm_out, name="temporal_attn")

    x   = Dense(dense_units, use_bias=False, name="fc1")(context)
    x   = BatchNormalization(name="fc1_bn")(x)
    x   = Activation("relu", name="fc1_relu")(x)
    x   = Dropout(dropout, name="fc1_drop")(x)
    out = Dense(n_bins, activation="linear", name="output")(x)

    train_model = Model(inp, out,                  name="LSTM_Attention")
    debug_model = Model(inp, [out, attn_weights],  name="LSTM_Attention_Debug")

    train_model.compile(optimizer=Adam(lr), loss="mse", metrics=["mae"])
    return train_model, debug_model


# ── Inference ──────────────────────────────────────────────────────────────────
def enhance_with_lstm(y_noisy:   np.ndarray,
                       model:     tf.keras.Model,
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
    Y_pred     = model.predict(X_norm, batch_size=256, verbose=0)
    enh_mag    = np.expm1(np.clip(Y_pred.T, 0, None)).astype(np.float32)
    return istft_from_mag_phase(enh_mag, phase, length=len(y_noisy))
