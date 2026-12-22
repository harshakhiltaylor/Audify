# =============================================================================
# utils/audio.py — Audio I/O and STFT utilities
# =============================================================================

import io
import os
import subprocess
import tempfile

import numpy as np
import scipy.signal.windows
import librosa
import soundfile as sf

# ── Constants ─────────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
WIN_LENGTH  = 512
HOP_LENGTH  = 256
N_FFT       = 512
N_BINS      = 257      # N_FFT // 2 + 1
CONTEXT     = 1        # ±1 frame context
INPUT_DIM   = (2 * CONTEXT + 1) * N_BINS   # 771
T_SEQ       = 11       # LSTM sequence length
CUTOFF_BIN  = 250      # bins above ~7.8 kHz were almost empty in training


def load_audio_bytes(data: bytes) -> np.ndarray:
    """Load raw audio bytes (wav/mp3/webm/m4a) → mono float32 at 16 kHz."""
    try:
        with io.BytesIO(data) as buf:
            y, _ = librosa.load(buf, sr=SAMPLE_RATE, mono=True)
    except sf.LibsndfileError:
        # libsndfile cannot read browser recordings (WebM/Opus, MP4/AAC).
        y = _decode_with_ffmpeg(data)
    if len(y) == 0:
        raise ValueError("The audio is empty.")
    return y.astype(np.float32)


def _decode_with_ffmpeg(data: bytes) -> np.ndarray:
    """Decode any format ffmpeg understands. Raises ValueError if it cannot."""
    # A real file, not a pipe: MP4 needs a seekable input.
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "input")
        with open(path, "wb") as f:
            f.write(data)
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path,
             "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
            capture_output=True,
        )
    if proc.returncode != 0:
        raise ValueError("Unsupported or corrupted audio file.")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def load_audio_path(path: str) -> np.ndarray:
    """Load audio file from disk → mono float32 at 16 kHz."""
    y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return y.astype(np.float32)


def compute_stft(y: np.ndarray):
    """
    Compute STFT with Hanning window.
    Returns:
        mag   : (N_BINS, T) float32
        phase : (N_BINS, T) complex64  unit-norm phasors
    """
    win   = scipy.signal.windows.hann(WIN_LENGTH, sym=False).astype(np.float32)
    D     = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH,
                         win_length=WIN_LENGTH, window=win, center=True)
    mag   = np.abs(D).astype(np.float32)
    phase = D / (mag + 1e-8)
    return mag, phase


def istft_from_mag_phase(mag: np.ndarray, phase: np.ndarray,
                          length: int = None) -> np.ndarray:
    """Reconstruct waveform from enhanced magnitude + noisy phase."""
    win = scipy.signal.windows.hann(WIN_LENGTH, sym=False).astype(np.float32)
    y   = librosa.istft(mag * phase, hop_length=HOP_LENGTH,
                        win_length=WIN_LENGTH, window=win,
                        center=True, length=length)
    return y.astype(np.float32)


def log_magnitude(mag: np.ndarray) -> np.ndarray:
    """Apply log(1+x) compression."""
    return np.log1p(mag).astype(np.float32)


def band_limit(log_mag: np.ndarray) -> np.ndarray:
    """
    Silence the bins next to 8 kHz.
    The training audio was downsampled from 48 kHz, which left them almost
    empty. Audio recorded at 16 kHz has energy there, and input this far from
    the training data ruins the output of both models.
    """
    out = log_mag.copy()
    out[CUTOFF_BIN:] = 0.0
    return out


def stack_context(log_mag: np.ndarray, context: int = CONTEXT) -> np.ndarray:
    """
    Stack ±context neighbour frames.
    Args:  log_mag (N_BINS, T)
    Returns: (T, (2*context+1)*N_BINS)
    """
    padded = np.pad(log_mag, ((0, 0), (context, context)), mode="edge")
    T      = log_mag.shape[1]
    return np.array(
        [padded[:, t : t + 2 * context + 1].flatten(order="F")
         for t in range(T)],
        dtype=np.float32,
    )


def build_lstm_sequences(log_mag: np.ndarray, t_seq: int = T_SEQ) -> np.ndarray:
    """
    Build sliding-window sequences for LSTM input.
    Args:  log_mag (N_BINS, T)
    Returns: (T, T_SEQ, N_BINS)
    """
    pad    = t_seq // 2
    padded = np.pad(log_mag, ((0, 0), (pad, pad)), mode="edge")
    T      = log_mag.shape[1]
    return np.array(
        [padded[:, t : t + t_seq].T for t in range(T)],
        dtype=np.float32,
    )


def audio_to_b64(y: np.ndarray) -> str:
    """Encode waveform as base64 WAV string."""
    import base64
    buf = io.BytesIO()
    sf.write(buf, y, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
